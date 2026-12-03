"""Tests for runtime.evolve — 失败信号、提案、经验库与 dry-run 对照。"""

import json

from runtime.evolve.models import HarnessChange
from runtime.evolve.probe import probe_dry_run, score_events
from runtime.evolve.propose import propose_change, summarize_signals
from runtime.evolve.signals import analyze_events
from runtime.evolve.store import (
    append_entry, load_entries, load_proposal, save_proposal, summarize_for_prompt,
)


def _llm(step: int, content: str = "", tool_calls=None) -> dict:
    return {
        "type": "llm_response",
        "thread_id": "main",
        "seq": step,
        "content": content,
        "tool_calls": tool_calls or [],
        "usage": {"total_tokens": 100},
    }


def _tool(name: str, success: bool = True, content: str = "ok") -> dict:
    return {
        "type": "tool_result",
        "thread_id": "main",
        "tool": name,
        "success": success,
        "content": content,
    }


class TestSignals:
    def test_tool_error(self):
        events = [
            _llm(1, tool_calls=[{"name": "web_fetch", "args": {"url": "x"}}]),
            _tool("web_fetch", success=False, content="429"),
        ]
        signals = analyze_events(events, run_id="r1")
        errors = [s for s in signals if s.kind == "tool_error"]
        assert len(errors) == 1
        assert errors[0].tool == "web_fetch"
        assert "429" in errors[0].detail

    def test_loop(self):
        tc = [{"name": "read_file", "args": {"path": "a.txt"}}]
        events = [_llm(i, tool_calls=tc) for i in range(1, 4)]
        signals = analyze_events(events, run_id="r1")
        loops = [s for s in signals if s.kind == "loop"]
        assert len(loops) == 1
        assert loops[0].tool == "read_file"

    def test_max_steps(self):
        tc = [{"name": "web_search", "args": {"q": "x"}}]
        events = [_llm(i, tool_calls=tc) for i in range(1, 4)]
        signals = analyze_events(events, run_id="r1", max_steps=3)
        kinds = {s.kind for s in signals}
        assert "max_steps" in kinds

    def test_no_output(self):
        events = [_llm(1, content=""), _llm(2, content="", tool_calls=[])]
        signals = analyze_events(events, run_id="r1")
        assert any(s.kind == "no_output" for s in signals)

    def test_healthy_run_has_no_signals(self):
        events = [
            _llm(1, tool_calls=[{"name": "read_file", "args": {"path": "a"}}]),
            _tool("read_file"),
            _llm(2, content="完成"),
            {"type": "turn_done", "thread_id": "main", "steps": 2, "errors": []},
        ]
        assert analyze_events(events, run_id="r1") == []


class TestPropose:
    def test_loop_proposal(self):
        signals = analyze_events([_llm(i, tool_calls=[{"name": "read_file", "args": {"path": "a"}}])
                                  for i in range(1, 4)], run_id="r1")
        change = propose_change(signals, domain="ahr")
        assert change is not None
        assert change.target == "system_prompt"
        assert change.op == "add"
        assert change.domain == "ahr"

    def test_max_steps_proposal(self):
        signals = analyze_events([_llm(i, tool_calls=[{"name": "search", "args": {"q": "x"}}])
                                  for i in range(1, 3)], run_id="r1", max_steps=2)
        change = propose_change(signals, max_steps=2)
        assert change is not None
        assert change.target == "max_steps"
        assert change.payload["to"] == 12

    def test_tool_error_proposal(self):
        signals = analyze_events([
            _llm(1, tool_calls=[{"name": "web_fetch", "args": {"url": "x"}}]),
            _tool("web_fetch", success=False, content="timeout"),
        ], run_id="r1")
        change = propose_change(signals)
        assert change is not None
        assert change.target == "tool_guidance"

    def test_empty_signals(self):
        assert propose_change([]) is None
        assert summarize_signals([]) == "无失败信号"


class TestStore:
    def test_append_and_load(self, tmp_path):
        from runtime.evolve.models import ExperienceEntry, ProbeResult, RunScore
        change = HarnessChange(change_id="c1", target="system_prompt", op="add", payload={"text": "x"})
        probe = ProbeResult(
            task="t",
            baseline=RunScore(False, 3, 2, 100, 10.0),
            candidate=RunScore(True, 2, 1, 80, 8.0),
            adopted=True,
            evidence="ok",
        )
        entry = ExperienceEntry(ts="2026-12-03T00:00:00+08:00", domain="ahr", change=change, probe=probe,
                                lesson="采用 system_prompt 改动")
        append_entry(entry, base=tmp_path)
        loaded = load_entries(base=tmp_path)
        assert len(loaded) == 1
        assert loaded[0].change.change_id == "c1"
        assert "采用" in summarize_for_prompt("ahr", base=tmp_path)

    def test_proposal_roundtrip(self, tmp_path):
        change = HarnessChange(change_id="c2", target="max_steps", op="replace", payload={"to": 35})
        path = save_proposal(change, base=tmp_path)
        loaded = load_proposal(path)
        assert loaded.change_id == "c2"
        assert loaded.payload["to"] == 35
        assert json.loads(path.read_text())["target"] == "max_steps"


class TestProbe:
    def test_score_events(self):
        events = [
            _llm(1, tool_calls=[{"name": "read_file", "args": {"path": "a"}}]),
            _tool("read_file"),
            _llm(2, content="完成"),
            {"type": "turn_done", "thread_id": "main", "steps": 2, "total_duration_ms": 12.0},
        ]
        score = score_events(events, max_steps=10)
        assert score.success is True
        assert score.steps == 2
        assert score.tool_calls == 1
        assert score.tokens == 200

    def test_recovered_tool_error_still_success(self):
        events = [
            _llm(1, tool_calls=[{"name": "write_file", "args": {}}]),
            _tool("write_file", success=False, content="not allowed"),
            _llm(2, tool_calls=[{"name": "run_bash", "args": {}}]),
            _tool("run_bash", success=True),
            _llm(3, content="完成"),
            {"type": "turn_done", "thread_id": "main", "steps": 3},
        ]
        assert score_events(events, max_steps=8).success is True

    def test_trailing_tool_failure_is_not_success(self):
        events = [
            _llm(1, tool_calls=[{"name": "run_bash", "args": {}}]),
            _tool("run_bash", success=False, content="timeout"),
        ]
        assert score_events(events, max_steps=8).success is False

    def test_dry_run_does_not_adopt(self, tmp_path):
        change = HarnessChange(change_id="c3", target="system_prompt", op="add", payload={"text": "x"})
        result = probe_dry_run("task", change, baseline_run_dir=None)
        assert result.adopted is False
        assert "dry-run" in result.evidence

    def test_aggregate_majority_and_median(self):
        from runtime.evolve.probe import _aggregate
        from runtime.evolve.models import RunScore
        scores = [
            RunScore(True, 2, 1, 100, 1.0),
            RunScore(False, 4, 3, 300, 3.0),
            RunScore(True, 6, 5, 500, 5.0),
        ]
        agg = _aggregate(scores)
        assert agg.success is True
        assert agg.steps == 4
        assert agg.tokens == 300
        assert agg.tool_calls == 3

    def test_aggregate_even_median(self):
        from runtime.evolve.probe import _aggregate
        from runtime.evolve.models import RunScore
        agg = _aggregate([RunScore(True, 2, 0, 100, 1.0), RunScore(True, 4, 0, 300, 3.0)])
        assert agg.steps == 3
        assert agg.tokens == 200


class TestPersistSkill:
    def test_persist_skill_with_backup(self, tmp_path):
        from runtime.evolve.probe import persist_change
        skills_dir = tmp_path / "skills"
        target = skills_dir / "demo" / "SKILL.md"
        target.parent.mkdir(parents=True)
        target.write_text("old content", encoding="utf-8")

        change = HarnessChange(
            change_id="c4",
            target="skill",
            op="add",
            payload={"skill_name": "demo", "description": "desc", "text": "new body"},
        )
        path = persist_change(change, skills_dir=skills_dir)
        assert path is not None
        assert "new body" in path.read_text(encoding="utf-8")
        backups = list((skills_dir / ".bak").glob("demo-*.md"))
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == "old content"

    def test_persist_non_skill_is_noop(self, tmp_path):
        from runtime.evolve.probe import persist_change
        change = HarnessChange(change_id="c5", target="system_prompt", op="add", payload={"text": "x"})
        assert persist_change(change, skills_dir=tmp_path) is None