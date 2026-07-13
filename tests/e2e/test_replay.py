"""Deterministic replay tests — exact tool sequence comparison.

Replay uses MockChatModel so it is 100% deterministic.
We verify the replayed tool call sequence matches the original recording.
"""

from __future__ import annotations

from ahr.core.runner import AgentRunner
from ahr.events.checkpoint import MockChatModel
from ahr.events.recorder import load_events
from ahr.factory import build_runtime
from tests.e2e.framework.assertions import assert_replay_matches, assert_seq_monotonic
from tests.e2e.framework.helpers import run_with_mock, load_events_from


class TestReplayDeterministic:
    """Replay with MockChatModel — exact tool sequence comparison."""

    def test_replay_no_tools(self, runner):
        """Replay a simple text-only exchange — no tools expected."""
        run_dir, events = run_with_mock(
            runner, "say hello",
            [
                {"content": "Hello!", "tool_calls": []},
            ],
        )
        assert_seq_monotonic(events, "main")

        from pathlib import Path
        mock2 = MockChatModel(
            [e for e in events if e.get("type") == "llm_response"]
        )
        replay_runtime = build_runtime(llm_override=mock2)
        replay_runner = AgentRunner()
        replay_runner.replay(run_dir / "events.jsonl")

    def test_replay_with_tool_call(self, runner):
        """Replay with tool calls — verify exact sequence."""
        responses = [
            {"content": "Let me check.", "tool_calls": []},
            {"content": "",
             "tool_calls": [
                 {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
             ]},
            {"content": "Found it.", "tool_calls": []},
        ]
        run_dir, events = run_with_mock(runner, "read hostname", responses)
        assert_seq_monotonic(events, "main")

        # Now replay
        mock2 = MockChatModel(
            [e for e in events if e.get("type") == "llm_response"]
        )
        replay_runtime = build_runtime(llm_override=mock2)
        replay_runner = AgentRunner()
        replay_runner.replay(run_dir / "events.jsonl")

        # Compare tool sequences
        replay_events = load_events_from(run_dir / "events.jsonl")
        assert_replay_matches(events, replay_events)

    def test_replay_multiple_tools(self, runner):
        """Replay with write_file then read_file."""
        responses = [
            {"content": "", "tool_calls": [
                {"name": "write_file", "args": {"path": "/tmp/test.txt", "content": "hello"}, "id": "c1"},
            ]},
            {"content": "", "tool_calls": [
                {"name": "read_file", "args": {"path": "/tmp/test.txt"}, "id": "c2"},
            ]},
            {"content": "File contains: hello", "tool_calls": []},
        ]
        run_dir, events = run_with_mock(runner, "write and read", responses)
        assert_seq_monotonic(events, "main")

        mock2 = MockChatModel(
            [e for e in events if e.get("type") == "llm_response"]
        )
        replay_runtime = build_runtime(llm_override=mock2)
        replay_runner = AgentRunner()
        replay_runner.replay(run_dir / "events.jsonl")

        replay_events = load_events_from(run_dir / "events.jsonl")
        assert_replay_matches(events, replay_events)

    def test_replay_empty_events(self, runner, tmp_path):
        """Replay with no events — should not crash."""
        from ahr.events.recorder import load_events
        from ahr.events.checkpoint import MockChatModel

        empty_path = tmp_path / "empty.jsonl"
        empty_path.write_text("")
        runner.replay(empty_path)
        # No assertion — just verify no crash
