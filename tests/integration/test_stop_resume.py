"""Stop/resume: state reconstruction + resume flow — unique behaviors only."""

from pathlib import Path
import json

from tests.framework.helpers import load_events_from
from tests.framework.assertions import assert_seq_monotonic


class TestStateReconstruction:
    """2 tests: pending tool calls (manual events)."""

    def test_pending_tool_call(self):
        from harness.events.recorder import reconstruct_state
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1,
             "system_prompt": "", "tools": [], "model": "mock"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "do"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "",
             "tool_calls": [{"name": "echo", "args": {"text": "x"}, "id": "c1"}]},
        ]
        s = reconstruct_state(events)
        assert len(s.pending_tool_calls) == 1

    def test_mixed_pending_and_done(self):
        from harness.events.recorder import reconstruct_state
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1,
             "system_prompt": "", "tools": [], "model": "mock"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "do"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "",
             "tool_calls": [
                 {"name": "read_file", "args": {"path": "a"}, "id": "c1"},
                 {"name": "echo", "args": {"text": "x"}, "id": "c2"},
             ]},
            {"type": "tool_result", "thread_id": "main", "seq": 4,
             "tool": "read_file", "tool_call_id": "c1", "content": "data", "success": True},
        ]
        s = reconstruct_state(events)
        assert len(s.pending_tool_calls) == 1
        assert s.pending_tool_calls[0]["id"] == "c2"


class TestStopResumeIntegration:
    """2 tests: seq continuity, no auto-replay."""

    def test_resume_keeps_seq_contiguous(self, runner, tmp_path):
        from harness.events.checkpoint import MockChatModel
        from harness.events.schema import UserMessage
        from harness.events.recorder import EventRecorder
        from ahr.factory import build_runtime

        mock = MockChatModel([{"content": "Step 1", "tool_calls": []}])
        rt = build_runtime(llm_override=mock)
        run_dir = tmp_path / "resume_seq"; run_dir.mkdir(); ep = run_dir / "events.jsonl"
        with EventRecorder(str(ep), flush_interval=1) as rec:
            rec.record_raw("session_init", {"system_prompt": "", "tools": [], "model": "mock"})
            rec.record_raw("user_message", {"content": "do"})
            import asyncio; asyncio.run(rt.recorded_invoke("do", rec, run_dir, "main"))
        mock2 = MockChatModel([{"content": "Resumed", "tool_calls": []}])
        runner.resume(ep, run_dir, mock_llm=mock2)
        assert_seq_monotonic(load_events_from(ep), "main")

    def test_resume_discards_pending(self, runner, tmp_path):
        import json
        from harness.events.checkpoint import MockChatModel
        from harness.events.recorder import load_events
        ep = tmp_path / "pending.jsonl"
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1, "system_prompt": "", "tools": [], "model": "mock"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "write"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "",
             "tool_calls": [{"name": "write_file", "args": {"path": "/tmp/x.txt", "content": "hello"}, "id": "c1"}]},
        ]
        with open(ep, "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")
        run_dir = tmp_path / "pending_reeval"; run_dir.mkdir()
        (run_dir / "meta.json").write_text(json.dumps({"run_id": "x", "model": "mock"}))
        mock = MockChatModel([{"content": "Re-evaluating", "tool_calls": []}])
        runner.resume(ep, run_dir, mock_llm=mock)
        events2 = load_events(str(ep))
        replayed = [e for e in events2 if e.get("type") == "tool_result" and e.get("tool_call_id") == "c1"]
        assert len(replayed) == 0
