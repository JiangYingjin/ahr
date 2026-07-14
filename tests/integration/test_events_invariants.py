"""Event structure invariants + meta consistency — minimal orthogonal checks."""

from pathlib import Path
import json

from tests.framework.assertions import assert_event_types, assert_seq_monotonic, assert_no_orphan_tool_results
from tests.framework.helpers import run_with_mock, load_events_from


class TestEventInvariants:
    """3 tests: types, structure, done stats. Orphan and reconstruct covered by stop_resume."""

    def test_required_types_present_and_structure(self, runner, tmp_path):
        run_dir, events = run_with_mock(runner, "test", [
            {"content": "", "tool_calls": [
                {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
            ]},
            {"content": "Done", "tool_calls": []},
        ])
        assert_event_types(events, {"session_init", "user_message", "llm_response", "tool_result", "agent_done"})
        assert_seq_monotonic(events)
        assert_no_orphan_tool_results(events)

    def test_agent_done_carries_stats(self, runner, tmp_path):
        run_dir, events = run_with_mock(runner, "test", [{"content": "ok", "tool_calls": []}])
        done = [e for e in events if e["type"] == "agent_done"]
        assert len(done) == 1
        assert "events" in done[0] and "tool_calls" in done[0]


class TestMetaConsistency:
    """2 tests: basic structure + full cross-check. Resume meta covered by stop_resume."""

    def test_meta_has_required_fields(self, runner, tmp_path):
        run_dir, events = run_with_mock(runner, "test", [{"content": "ok", "tool_calls": []}])
        from tests.framework.assertions import assert_meta_present
        assert_meta_present(run_dir / "meta.json")

    def test_meta_full_cross_check(self, runner, tmp_path):
        run_dir, events = run_with_mock(runner, "test", [
            {"content": "", "tool_calls": [
                {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
            ], "usage": {"prompt_tokens": 500, "completion_tokens": 300,
                         "cache_read_tokens": 400, "input_tokens": 100,
                         "cost_details": {"upstream_inference_cost": 0.005}}},
            {"content": "Done", "tool_calls": [],
             "usage": {"prompt_tokens": 200, "completion_tokens": 80, "cache_read_tokens": 0, "input_tokens": 200,
                       "cost_details": {"upstream_inference_cost": 0.002}}},
        ])
        from tests.framework.assertions import assert_meta_matches_events
        assert_meta_matches_events(run_dir / "events.jsonl", run_dir / "meta.json")


def test_aggregate_usage_duration():
    """aggregate_usage 从首尾 event ts 计算 total_duration_ms。"""
    from ahr.utils.meta import aggregate_usage
    import json, tempfile
    from pathlib import Path

    events = [
        {"type": "session_init", "ts": "2026-07-14T10:00:00.000+08:00"},
        {"type": "llm_response", "ts": "2026-07-14T10:00:00.100+08:00",
         "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
        {"type": "tool_result",  "ts": "2026-07-14T10:00:00.250+08:00"},
        {"type": "agent_done",   "ts": "2026-07-14T10:00:01.500+08:00"},
    ]
    fp = Path(tempfile.mktemp(suffix=".jsonl"))
    fp.write_text("\n".join(json.dumps(e) for e in events))
    result = aggregate_usage(fp)
    fp.unlink()

    assert result["total_duration_ms"] == 1500.0, f"total_duration_ms={result['total_duration_ms']} (预期 1500.0)"
    assert result["prompt_tokens"] == 5
    assert result["completion_tokens"] == 3
    assert result["tool_calls"] == 1
