"""Event structure invariants + meta consistency — minimal orthogonal checks."""

import json

from tests.framework import assert_event_types, assert_seq_monotonic, assert_no_orphan_tool_results
from tests.framework import run_with_mock


class TestEventInvariants:
    """3 tests: types, structure, done stats. Orphan and reconstruct covered by stop_resume."""

    def test_required_types_present_and_structure(self, tmp_path):
        run_dir, events = run_with_mock("test", [
            {"content": "", "tool_calls": [
                {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
            ]},
            {"content": "Done", "tool_calls": []},
        ])
        assert_event_types(events, {"session_init", "user_message", "llm_response", "tool_result", "turn_done"})
        assert_seq_monotonic(events)
        assert_no_orphan_tool_results(events)

    def test_step_done_carries_stats(self, tmp_path):
        run_dir, events = run_with_mock("test", [{"content": "ok", "tool_calls": []}])
        done = [e for e in events if e["type"] == "turn_done"]
        assert len(done) == 1
        assert "tool_calls" in done[0]


class TestMetaConsistency:
    """2 tests: basic structure + full cross-check. Resume meta covered by stop_resume."""

    def test_meta_has_required_fields(self, tmp_path):
        run_dir, events = run_with_mock("test", [{"content": "ok", "tool_calls": []}])
        from tests.framework import assert_meta_present
        assert_meta_present(run_dir / "meta.json")

    def test_meta_full_cross_check(self, tmp_path):
        run_dir, events = run_with_mock("test", [
            {"content": "", "tool_calls": [
                {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
            ], "usage": {"prompt_tokens": 500, "completion_tokens": 300,
                         "cache_read_tokens": 400, "input_tokens": 100,
                         "cost_details": {"upstream_inference_cost": 0.005}}},
            {"content": "Done", "tool_calls": [],
             "usage": {"prompt_tokens": 200, "completion_tokens": 80, "cache_read_tokens": 0, "input_tokens": 200,
                       "cost_details": {"upstream_inference_cost": 0.002}}},
        ])
        from tests.framework import assert_meta_matches_events, assert_cross_validate, assert_meta_present
        assert_meta_present(run_dir / "meta.json")
        assert_meta_matches_events(run_dir / "events.jsonl", run_dir / "meta.json")
        meta = json.loads(open(run_dir / "meta.json").read())
        assert_cross_validate(events, meta)

    def test_custom_run_id_persists_in_meta(self, tmp_path):
        import asyncio
        from runtime.events.runs import run_session
        from runtime.events.store import new_run_dir
        from runtime.core.mock_llm import MockLLMClient
        from runtime.factory import build_runtime
        from runtime.settings import settings as _s

        mock = MockLLMClient([{"content": "hello", "tool_calls": []}])
        rt = build_runtime(llm_override=mock)
        orig = _s.log_dir
        _s.log_dir = tmp_path
        try:
            result = asyncio.run(run_session(rt, "hi", new_run_dir("intg-run-001")))
            assert result.run_id == "intg-run-001"
            meta = json.loads((result.run_dir / "meta.json").read_text())
            assert meta.get("run_id") == "intg-run-001"
        finally:
            _s.log_dir = orig
