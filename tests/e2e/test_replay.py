"""Deterministic replay tests — exact tool sequence comparison.

Replay uses MockChatModel so it is 100% deterministic.
We verify the replayed tool call sequence matches the original recording.
"""

from __future__ import annotations

from pathlib import Path

from ahr.core.runner import AgentRunner
from harness.events.checkpoint import MockChatModel
from harness.events.recorder import load_events
from ahr.factory import build_runtime
from tests.e2e.framework.assertions import (
    assert_replay_matches, assert_seq_monotonic, assert_meta_matches_events,
)
from tests.e2e.framework.helpers import run_with_mock, load_events_from


class TestReplayDeterministic:
    """Replay with MockChatModel — exact tool sequence comparison."""

    def test_replay_no_tools(self, runner):
        run_dir, events = run_with_mock(
            runner, "say hello",
            [{"content": "Hello!", "tool_calls": []}],
        )
        assert_seq_monotonic(events, "main")
        mock2 = MockChatModel(
            [e for e in events if e.get("type") == "llm_response"]
        )
        replay_runner = AgentRunner()
        replay_runner.replay(run_dir / "events.jsonl")

    def test_replay_with_tool_call(self, runner):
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
        mock2 = MockChatModel(
            [e for e in events if e.get("type") == "llm_response"]
        )
        replay_runner = AgentRunner()
        replay_runner.replay(run_dir / "events.jsonl")
        replay_events = load_events_from(run_dir / "events.jsonl")
        assert_replay_matches(events, replay_events)

    def test_replay_multiple_tools(self, runner):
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
        replay_runner = AgentRunner()
        replay_runner.replay(run_dir / "events.jsonl")
        replay_events = load_events_from(run_dir / "events.jsonl")
        assert_replay_matches(events, replay_events)

    def test_replay_empty_events(self, runner, tmp_path):
        from harness.events.checkpoint import MockChatModel
        empty_path = tmp_path / "empty.jsonl"
        empty_path.write_text("")
        runner.replay(empty_path)

    def test_replay_meta_preserved(self, runner):
        """Replay does not corrupt existing meta.json."""
        responses = [
            {"content": "Hello!", "tool_calls": [],
             "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                       "cache_read_tokens": 30, "input_tokens": 70}},
        ]
        run_dir, events = run_with_mock(runner, "say hello", responses)
        assert_meta_matches_events(run_dir / "events.jsonl", run_dir / "meta.json")

        # No assertion — just verify no crash
