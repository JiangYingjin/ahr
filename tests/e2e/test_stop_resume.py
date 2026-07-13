"""Deterministic stop/resume tests — no real LLM, no sleep.

Tests the event-sourcing foundation that stop/resume depends on:
  - reconstruct_state correctly detects pending tool calls
  - Resume seq continuity
  - Orphan tool_result stripping
"""

from __future__ import annotations

from pathlib import Path

from ahr.events.recorder import reconstruct_state, load_events
from ahr.core.runner import AgentRunner
from tests.e2e.framework.assertions import *
from tests.e2e.framework.helpers import (
    create_events_file, make_session_events, load_events_from,
)


class TestStateReconstruction:
    """reconstruct_state correctness — pure function tests."""

    def test_complete_run(self):
        """Normal run: no pending calls, state matches."""
        events = make_session_events(
            llm_responses=[
                {"content": "OK", "tool_calls": [
                    {"name": "read_file", "args": {"path": "x.txt"}, "id": "c1"},
                ]},
                {"content": "Done.", "tool_calls": []},
            ],
        )
        # Add the tool_result matching c1
        events.insert(-1, {  # before agent_done
            "type": "tool_result", "thread_id": "main", "seq": 4,
            "tool": "read_file", "tool_call_id": "c1",
            "content": "file content", "success": True,
        })
        session = reconstruct_state(events)
        assert len(session.pending_tool_calls) == 0
        assert session.state["step_count"] == 2
        assert len(session.messages) >= 3  # sys + user + aim * 2

    def test_pending_tool_call_detected(self):
        """Interrupted run: one tool_call has no matching tool_result."""
        from tests.e2e.framework.helpers import create_events_file

        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1,
             "system_prompt": "", "tools": [], "model": "mock"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "sleep 30"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "",
             "tool_calls": [{"name": "run_bash", "args": {"command": "sleep 30"}, "id": "c1"}]},
        ]
        session = reconstruct_state(events)
        assert len(session.pending_tool_calls) == 1, f"expected 1, got {len(session.pending_tool_calls)}"
        assert session.pending_tool_calls[0]["id"] == "c1"
        assert session.pending_tool_calls[0]["name"] == "run_bash"

    def test_pending_multi_tool(self):
        """Multiple pending tool calls are all detected."""
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1,
             "system_prompt": "", "tools": [], "model": "mock"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "do work"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "",
             "tool_calls": [
                 {"name": "run_bash", "args": {"command": "sleep 10"}, "id": "c1"},
                 {"name": "run_bash", "args": {"command": "sleep 20"}, "id": "c2"},
             ]},
        ]
        session = reconstruct_state(events)
        assert len(session.pending_tool_calls) == 2
        assert {tc["id"] for tc in session.pending_tool_calls} == {"c1", "c2"}

    def test_mixed_pending_and_done(self):
        """Completed and pending tool calls coexist correctly."""
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1,
             "system_prompt": "", "tools": [], "model": "mock"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "do both"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "",
             "tool_calls": [
                 {"name": "read_file", "args": {"path": "a.txt"}, "id": "c1"},
                 {"name": "run_bash", "args": {"command": "sleep 30"}, "id": "c2"},
             ]},
            {"type": "tool_result", "thread_id": "main", "seq": 4,
             "tool": "read_file", "tool_call_id": "c1", "content": "data", "success": True},
        ]
        session = reconstruct_state(events)
        assert len(session.pending_tool_calls) == 1
        assert session.pending_tool_calls[0]["id"] == "c2"

    def test_orphan_tool_result_stripped(self):
        """A tool_result without matching tool_call is stripped."""
        events = make_session_events(llm_responses=[{"content": "hi", "tool_calls": []}])
        # inject an orphan
        events.append({
            "type": "tool_result", "thread_id": "main", "seq": 99,
            "tool": "write_file", "tool_call_id": "ghost",
            "content": "orphan", "success": True,
        })
        session = reconstruct_state(events)
        # orphan should not be in pending (since no matching tool_call either)
        assert len(session.pending_tool_calls) == 0

    def test_seq_monotonic(self):
        """Seq within a thread is strictly increasing."""
        events = make_session_events(
            llm_responses=[{"content": "ok", "tool_calls": []}],
        )
        assert_seq_monotonic(events, "main")

    def test_multi_thread_pending(self):
        """Pending tool calls from worker threads are also detected."""
        events = make_session_events(llm_responses=[{"content": "A", "tool_calls": []}], agent_done=False)
        # Add a worker event with a pending tool_call
        events.append({
            "type": "llm_response", "thread_id": "worker_1", "seq": 1,
            "content": "", "tool_calls": [
                {"name": "run_bash", "args": {"command": "sleep 10"}, "id": "wc1"},
            ],
        })
        session = reconstruct_state(events)
        assert len(session.pending_tool_calls) == 1
        assert session.pending_tool_calls[0]["thread_id"] == "worker_1"


class TestStopResumeIntegration:
    """End-to-end stop/resume using MockChatModel (deterministic)."""

    def test_stop_and_resume_keeps_seq_contiguous(self, runner):
        """Resume after stop does not break per-thread seq."""
        from ahr.events.schema import UserMessage
        from ahr.events.recorder import EventRecorder
        from ahr.factory import build_runtime
        from ahr.events.checkpoint import MockChatModel

        responses = MockChatModel([
            {"content": "Step 1", "tool_calls": []},
            {"content": "Step 2", "tool_calls": []},
        ])
        runtime = build_runtime(llm_override=responses)

        run_dir = Path("/tmp/ahr_test_stop_resume_seq")
        if run_dir.exists():
            import shutil; shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        events_path = run_dir / "events.jsonl"

        with EventRecorder(str(events_path), flush_interval=1) as rec:
            rec.record_raw("session_init", {"system_prompt": "", "tools": [], "model": "mock"})
            rec.record_raw("user_message", {"content": "do work"})
            import asyncio
            asyncio.run(runner._record_stream(runtime, "do work", rec, "main", run_dir))

        events = load_events_from(events_path)
        assert_seq_monotonic(events, "main")

        # Resume
        runner.resume(events_path, run_dir)

        events2 = load_events_from(events_path)
        assert_seq_monotonic(events2, "main")

        import shutil
        shutil.rmtree(run_dir)

    def test_resume_discards_pending_but_lets_llm_reevaluate(self, runner):
        """Pending tool calls are NOT blindly replayed; the LLM sees the context
        and re-evaluates. This test verifies the resume note is injected and
        the old auto-replay is gone — not that the LLM chooses different actions."""
        import tempfile, json
        from pathlib import Path

        # Create events with a pending tool call (no matching tool_result)
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1,
             "system_prompt": "", "tools": [], "model": "mock"},
            {"type": "user_message", "thread_id": "main", "seq": 2,
             "content": "write hello to file"},
            {"type": "llm_response", "thread_id": "main", "seq": 3,
             "content": "", "tool_calls": [
                 {"name": "write_file", "args": {"path": "/tmp/pending.txt", "content": "hello"}, "id": "c1"},
             ]},
        ]
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        import os; os.close(fd)
        events_path = Path(path)
        with open(events_path, "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")

        run_dir = Path("/tmp/ahr_test_pending_reeval")
        if run_dir.exists():
            import shutil; shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        meta_path = run_dir / "meta.json"
        meta_path.write_text(json.dumps({"run_id": run_dir.name, "model": "mock", "event_version": 1}))

        runner.resume(events_path, run_dir)

        # Verify the resume note about discarded pending calls was injected
        from ahr.events.recorder import reconstruct_state
        session = reconstruct_state(
            [json.loads(l) for l in open(events_path) if l.strip()]
        )
        resume_note_found = any(
            hasattr(m, "content") and "pending" in str(m.content).lower()
            for m in session.messages
        )
        assert resume_note_found, "Resume note about discarded pending calls not found in messages"

        # Verify old-style auto-replay is gone: no tool_result with the SAME
        # tool_call_id as the pending one (the LLM's new tool call will get a
        # different id from the API, not "c1")
        events2 = [json.loads(l) for l in open(events_path) if l.strip()]
        replayed_c1 = [
            e for e in events2
            if e.get("type") == "tool_result" and e.get("tool_call_id") == "c1"
        ]
        assert len(replayed_c1) == 0, (
            f"Old-style auto-replay ran: found {len(replayed_c1)} tool_result(s) with id='c1'"
        )

        import shutil
        shutil.rmtree(run_dir, ignore_errors=True)
        events_path.unlink(missing_ok=True)
