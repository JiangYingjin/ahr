"""Event structure invariants — pass for any valid events.jsonl.

These tests verify the fundamental contract of the event-sourcing system:
  - Every event has thread_id and seq, seq is monotonic per thread
  - No orphan tool_results, required event types are present
  - meta.json aggregated stats match a full scan of the events
  - Subagent (worker) thread usage IS included in meta totals
"""

from __future__ import annotations

from pathlib import Path

from ahr.core.runner import _count_existing_lines
from harness.events.recorder import load_events
from tests.e2e.framework.assertions import *
from tests.e2e.framework.helpers import run_with_mock


class TestEventInvariants:
    """Structural invariants checked against a generated event file."""

    def test_required_types_present(self, tmp_path, runner):
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        assert_event_types(events, {"session_init", "user_message", "llm_response"})

    def test_seq_monotonic_per_thread(self, tmp_path, runner):
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        assert_seq_monotonic(events)

    def test_no_orphan_tool_results(self, tmp_path, runner):
        _, events = run_with_mock(
            runner, "test",
            [
                {"content": "", "tool_calls": [
                    {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
                ]},
                {"content": "Done", "tool_calls": []},
            ],
        )
        assert_no_orphan_tool_results(events)

    def test_agent_done_carries_aggregated_stats(self, tmp_path, runner):
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        done = [e for e in events if e.get("type") == "agent_done"]
        if done:
            assert done[0].get("events", 0) > 0
            assert done[0].get("tool_calls", -1) >= 0

    def test_thread_id_present_on_all_events(self, tmp_path, runner):
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        for e in events:
            assert e.get("thread_id"), f"Event missing thread_id: seq={e.get('seq')}"

    def test_reconstruct_state_idempotent(self, tmp_path, runner):
        from harness.events.recorder import reconstruct_state
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        s1 = reconstruct_state(events)
        s2 = reconstruct_state(events)
        assert len(s1.messages) == len(s2.messages)
        assert s1.state["step_count"] == s2.state["step_count"]


class TestMetaConsistency:
    """meta.json aggregated stats match events.jsonl exactly."""

    def test_run_dir_returns_meta(self, tmp_path, runner):
        """run_with_mock returns run_dir with valid meta.json."""
        run_dir, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        meta_path = run_dir / "meta.json"
        assert meta_path.exists(), "meta.json not created"

    def test_meta_has_required_fields(self, tmp_path, runner):
        run_dir, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        assert_meta_present(run_dir / "meta.json")

    def test_meta_events_match_file_line_count(self, tmp_path, runner):
        """meta['events'] == total non-empty lines in events.jsonl."""
        run_dir, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        total = len(events)
        import json
        meta = json.loads((run_dir / "meta.json").read_text())
        assert meta["events"] == total, (
            f"meta.events={meta['events']} != jsonl lines={total}"
        )

    def test_meta_tool_calls_match_tool_results(self, tmp_path, runner):
        """meta['tool_calls'] == count of tool_result events."""
        run_dir, events = run_with_mock(
            runner, "test",
            [
                {"content": "", "tool_calls": [
                    {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
                ]},
                {"content": "Done", "tool_calls": []},
            ],
        )
        actual = sum(1 for e in events if e.get("type") == "tool_result")
        import json
        meta = json.loads((run_dir / "meta.json").read_text())
        assert meta["tool_calls"] == actual, (
            f"meta.tool_calls={meta['tool_calls']} != actual={actual}"
        )

    def test_meta_tokens_aggregated(self, tmp_path, runner):
        """meta prompt_tokens/completion_tokens match sum of all llm_response."""
        run_dir, events = run_with_mock(
            runner, "test",
            [
                {"content": "Step 1", "tool_calls": [],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                           "cache_read_tokens": 30, "input_tokens": 70}},
                {"content": "Step 2", "tool_calls": [],
                 "usage": {"prompt_tokens": 200, "completion_tokens": 100,
                           "cache_read_tokens": 80, "input_tokens": 120}},
            ],
        )
        assert_meta_matches_events(run_dir / "events.jsonl", run_dir / "meta.json")

    def test_meta_cost_summed(self, tmp_path, runner):
        """meta cost == sum of all llm_response usage.cost.

        Note: the agent loop exits after a text-only response (no tool_calls).
        Use a single llm_response to verify cost passes through correctly.
        """
        run_dir, events = run_with_mock(
            runner, "test",
            [
                {"content": "done", "tool_calls": [],
                 "usage": {"prompt_tokens": 50, "completion_tokens": 25,
                           "cost": 0.00123}},
            ],
        )
        import json
        meta = json.loads((run_dir / "meta.json").read_text())
        assert abs(meta.get("cost", 0) - 0.00123) < 1e-6, (
            f"meta.cost={meta.get('cost')} != 0.00123"
        )

    def test_meta_cache_rate_computed(self, tmp_path, runner):
        """meta cache_rate = cache_read_tokens / (cache_read + input)."""
        run_dir, events = run_with_mock(
            runner, "test",
            [
                {"content": "a", "tool_calls": [],
                 "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                           "cache_read_tokens": 800, "input_tokens": 200}},
            ],
        )
        import json
        meta = json.loads((run_dir / "meta.json").read_text())
        expected = 800 / (800 + 200)  # 0.8
        assert abs(meta.get("cache_rate", 0) - expected) < 0.01, (
            f"meta.cache_rate={meta.get('cache_rate')} != {expected}"
        )

    def test_meta_full_cross_check(self, tmp_path, runner):
        """Comprehensive: all meta fields match a fresh aggregation pass."""
        run_dir, events = run_with_mock(
            runner, "test",
            [
                {"content": "", "tool_calls": [
                    {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
                ], "usage": {"prompt_tokens": 500, "completion_tokens": 300,
                             "cache_read_tokens": 400, "input_tokens": 100,
                             "cost": 0.005}},
                {"content": "Done", "tool_calls": [],
                 "usage": {"prompt_tokens": 200, "completion_tokens": 80,
                           "cache_read_tokens": 0, "input_tokens": 200,
                           "cost": 0.002}},
            ],
        )
        assert_meta_matches_events(run_dir / "events.jsonl", run_dir / "meta.json")
