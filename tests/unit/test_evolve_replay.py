"""Tests for runtime.evolve.policy / replay — 策略决策与历史回放。"""

import json

from runtime.evolve.policy import (
    AggressivePolicy, ConservativePolicy, FixedPolicy, available_policies, build_policy,
)
from runtime.evolve.replay import compare, compare_structured, extract_decisions, replay


def _llm(seq: int, calls=None, content: str = "") -> dict:
    return {
        "type": "llm_response", "thread_id": "main", "seq": seq,
        "content": content, "tool_calls": calls or [],
    }


def _tool(name: str, success: bool, seq: int = 0) -> dict:
    return {
        "type": "tool_result", "thread_id": "main", "seq": seq,
        "tool": name, "success": success, "content": "ok" if success else "err",
    }


class TestPolicyDecide:
    def test_conservative_switches_after_two_failures(self):
        p = ConservativePolicy()
        assert p.decide({"consecutive_failures": 2, "remaining_steps": 20, "max_steps": 25}) == "switch"

    def test_conservative_stops_near_budget_end(self):
        p = ConservativePolicy()
        assert p.decide({"consecutive_failures": 0, "remaining_steps": 3, "max_steps": 25, "tool_calls": 2}) == "stop"
        assert p.decide({"consecutive_failures": 0, "remaining_steps": 1, "max_steps": 5, "tool_calls": 2}) == "stop"

    def test_conservative_keeps_last_step_for_answer(self):
        p = ConservativePolicy()
        assert p.decide({"consecutive_failures": 0, "remaining_steps": 2, "max_steps": 5, "tool_calls": 2}) == "continue"

    def test_conservative_continues_with_budget(self):
        p = ConservativePolicy()
        assert p.decide({"consecutive_failures": 0, "remaining_steps": 20, "max_steps": 25, "tool_calls": 2}) == "continue"

    def test_aggressive_parallel_when_multiple_calls(self):
        p = AggressivePolicy()
        assert p.decide({"consecutive_failures": 0, "remaining_steps": 20, "max_steps": 25,
                         "pending_parallel": 2}) == "parallel"

    def test_aggressive_switches_after_three_failures(self):
        p = AggressivePolicy()
        assert p.decide({"consecutive_failures": 3, "remaining_steps": 20, "max_steps": 25}) == "switch"

    def test_fixed_follows_history(self):
        p = FixedPolicy()
        assert p.decide({"suggested": "retry"}) == "retry"

    def test_build_policy_unknown(self):
        assert set(available_policies()) == {"fixed", "conservative", "aggressive"}
        try:
            build_policy("nope")
        except ValueError as exc:
            assert "unknown policy" in str(exc)
        else:
            raise AssertionError("expected ValueError")


class TestExtractDecisions:
    def test_actions_and_state(self):
        events = [
            _llm(1, calls=[{"name": "a"}, {"name": "b"}]),
            _tool("a", True),
            _tool("b", True),
            _llm(2, calls=[{"name": "a"}]),
            _tool("a", False),
            _llm(3, content="完成"),
        ]
        decisions = extract_decisions(events, max_steps=10)
        assert [d.action_taken for d in decisions] == ["parallel", "continue", "stop"]
        assert decisions[1].state_digest["tool_calls"] == 2
        assert decisions[2].state_digest["remaining_steps"] == 7

    def test_retry_detected(self):
        events = [
            _llm(1, calls=[{"name": "web_fetch"}]),
            _tool("web_fetch", False),
            _llm(2, calls=[{"name": "web_fetch"}]),
        ]
        decisions = extract_decisions(events)
        assert decisions[1].action_taken == "retry"


class TestReplay:
    def test_fixed_matches_history(self):
        events = [
            _llm(1, calls=[{"name": "a"}]),
            _tool("a", True),
            _llm(2, content="完成"),
        ]
        decisions = extract_decisions(events)
        result = replay(FixedPolicy(), decisions, outcome=True, run_id="r1")
        assert result.decision_diffs == 0
        assert result.saved_steps == 0
        assert result.simulated_steps == len(decisions)

    def test_conservative_switches_on_failures(self):
        events = [
            _llm(1, calls=[{"name": "a"}]),
            _tool("a", False),
            _tool("a", False),
            _llm(2, calls=[{"name": "a"}]),
            _llm(3, content="完成"),
        ]
        decisions = extract_decisions(events, max_steps=10)
        result = replay(ConservativePolicy(), decisions, outcome=True, run_id="r1")
        assert result.decision_diffs >= 1

    def test_early_stop_marks_note(self):
        events = [
            _llm(1, calls=[{"name": "a"}]),
            _tool("a", True),
            _llm(2, calls=[{"name": "a"}]),
            _llm(3, calls=[{"name": "a"}]),
            _llm(4, calls=[{"name": "a"}]),
            _llm(5, content="完成"),
        ]
        decisions = extract_decisions(events, max_steps=5)
        result = replay(ConservativePolicy(), decisions, outcome=True, run_id="r1")
        assert result.saved_steps > 0
        assert "提前停止" in result.note


class TestCompare:
    def test_compare_markdown_and_structured(self, tmp_path):
        events = [
            _llm(1, calls=[{"name": "a"}]),
            _tool("a", True),
            _llm(2, content="完成"),
            {"type": "turn_done", "thread_id": "main", "steps": 2},
        ]
        run_dir = tmp_path / "run-x"
        run_dir.mkdir()
        path = run_dir / "events.jsonl"
        path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")

        policies = [FixedPolicy(), ConservativePolicy()]
        md = compare(policies, [str(path)], max_steps=10)
        assert "| policy |" in md
        assert "fixed" in md and "conservative" in md
        assert "离线回放" in md

        structured = compare_structured(policies, [str(path)], max_steps=10)
        assert len(structured) == 2
        assert structured[0]["run_id"] == "run-x"