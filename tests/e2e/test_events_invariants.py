"""Event structure invariants — pass for any valid events.jsonl.

These tests verify the fundamental contract of the event-sourcing system:
  - Every event has thread_id and seq
  - seq is monotonic per thread
  - No orphan tool_results
  - Required event types are present
"""

from __future__ import annotations

from ahr.events.recorder import load_events
from tests.e2e.framework.assertions import *


class TestEventInvariants:
    """Structural invariants checked against a generated event file."""

    def test_required_types_present(self, tmp_path, runner):
        """Basic run produces session_init + user_message + llm_response."""
        from tests.e2e.framework.helpers import run_with_mock
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        assert_event_types(events, {"session_init", "user_message", "llm_response"})

    def test_seq_monotonic_per_thread(self, tmp_path, runner):
        """Events within each thread have strictly increasing seq."""
        from tests.e2e.framework.helpers import run_with_mock
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        assert_seq_monotonic(events)

    def test_no_orphan_tool_results(self, tmp_path, runner):
        """Every tool_result must have a matching tool_call."""
        from tests.e2e.framework.helpers import run_with_mock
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
        """agent_done events contain cumulative tool_calls and events counts."""
        from tests.e2e.framework.helpers import run_with_mock
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        done = [e for e in events if e.get("type") == "agent_done"]
        if done:
            assert done[0].get("events", 0) > 0
            assert done[0].get("tool_calls", -1) >= 0

    def test_thread_id_present_on_all_events(self, tmp_path, runner):
        """Every event must have a thread_id."""
        from tests.e2e.framework.helpers import run_with_mock
        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        for e in events:
            assert e.get("thread_id"), f"Event missing thread_id: seq={e.get('seq')}"

    def test_reconstruct_state_idempotent(self, tmp_path, runner):
        """reconstruct_state on the same events twice produces the same result."""
        from tests.e2e.framework.helpers import run_with_mock
        from ahr.events.recorder import reconstruct_state

        _, events = run_with_mock(
            runner, "test",
            [{"content": "ok", "tool_calls": []}],
        )
        s1 = reconstruct_state(events)
        s2 = reconstruct_state(events)
        assert len(s1.messages) == len(s2.messages)
        assert s1.state["step_count"] == s2.state["step_count"]
