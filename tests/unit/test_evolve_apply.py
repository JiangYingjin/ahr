"""已采用改动的生效链路：applied 账本、prompt 注入、预算覆盖、回滚。"""
from __future__ import annotations

from runtime.evolve.apply import (
    adopt_change,
    current_applied,
    load_records,
    overlay_max_steps,
    overlay_prompt,
    rollback,
)
from runtime.evolve.models import HarnessChange


def _prompt_change(cid: str = "c1", text: str = "Prefer run_bash for counting.") -> HarnessChange:
    return HarnessChange(change_id=cid, target="system_prompt", op="add",
                         payload={"text": text}, domain="ahr")


def test_adopt_and_overlay(tmp_path):
    base = tmp_path / "evolve"
    adopt_change(_prompt_change(), evidence="test", base=base)
    assert len(current_applied(base=base)) == 1
    text = overlay_prompt(base=base)
    assert "Prefer run_bash" in text
    assert overlay_max_steps(25, base=base) == 25


def test_domain_filter(tmp_path):
    base = tmp_path / "evolve"
    adopt_change(_prompt_change(), base=base)
    assert overlay_prompt(domain="ahr", base=base)
    assert overlay_prompt(domain="other", base=base) == ""


def test_max_steps_overlay(tmp_path):
    base = tmp_path / "evolve"
    change = HarnessChange(change_id="c2", target="max_steps", op="replace",
                           payload={"to": 12}, domain="ahr")
    adopt_change(change, base=base)
    assert overlay_max_steps(25, base=base) == 12


def test_rollback_appends_and_deactivates(tmp_path):
    base = tmp_path / "evolve"
    adopt_change(_prompt_change(), base=base)
    entry = rollback("c1", base=base)
    assert entry["action"] == "rollback"
    assert current_applied(base=base) == []
    assert overlay_prompt(base=base) == ""
    # 账本只追加，不删除历史
    assert [r["action"] for r in load_records(base)] == ["adopt", "rollback"]


def test_rollback_unknown_raises(tmp_path):
    try:
        rollback("missing", base=tmp_path / "evolve")
    except KeyError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected KeyError")


def test_skill_adopt_and_rollback_restores_backup(tmp_path):
    base = tmp_path / "evolve"
    skills = tmp_path / "skills"
    old = skills / "counting" / "SKILL.md"
    old.parent.mkdir(parents=True)
    old.write_text("old body", encoding="utf-8")

    change = HarnessChange(change_id="c3", target="skill", op="add",
                           payload={"skill_name": "counting", "text": "new body"},
                           domain="ahr")
    record = adopt_change(change, skills_dir=skills, base=base)
    assert "new body" in old.read_text()
    assert record["skill_existed"] is True
    assert record["backup"]

    rollback("c3", base=base)
    assert old.read_text() == "old body"


def test_new_skill_rollback_removes_file(tmp_path):
    base = tmp_path / "evolve"
    skills = tmp_path / "skills"
    change = HarnessChange(change_id="c4", target="skill", op="add",
                           payload={"skill_name": "fresh", "text": "body"}, domain="ahr")
    adopt_change(change, skills_dir=skills, base=base)
    target = skills / "fresh" / "SKILL.md"
    assert target.exists()
    rollback("c4", base=base)
    assert not target.exists()


def test_skill_readopt_rollback_restores_immediately_previous(tmp_path):
    base = tmp_path / "evolve"
    skills = tmp_path / "skills"
    target = skills / "counting" / "SKILL.md"
    target.parent.mkdir(parents=True)
    target.write_text("v0", encoding="utf-8")

    for cid, text in (("c5", "v1"), ("c6", "v2")):
        adopt_change(HarnessChange(change_id=cid, target="skill", op="add",
                                   payload={"skill_name": "counting", "text": text},
                                   domain="ahr"), skills_dir=skills, base=base)
    assert "v2" in target.read_text()
    rollback("c6", base=base)
    assert "v1" in target.read_text()


def test_factory_injects_evolved_prompt_and_budget(tmp_path):
    from runtime.factory import build_agent
    from runtime.settings import Settings

    base = tmp_path / "evolve"
    adopt_change(_prompt_change(), base=base)
    adopt_change(HarnessChange(change_id="c2", target="max_steps", op="replace",
                               payload={"to": 12}, domain="ahr"), base=base)

    class FakeLLM:
        model_name = "fake"

    cfg = Settings(
        ahr_dir=tmp_path,
        agents_path=tmp_path / "AGENTS.md",
        skills_dir=tmp_path / "skills",
        evolve_apply="on",
        evolve_domain="all",
    )
    engine = build_agent(llm=FakeLLM(), tools=[], settings=cfg)
    assert "<evolved_harness>" in engine.system_prompt
    assert "Prefer run_bash" in engine.system_prompt
    assert engine.max_steps_hint == 12


def test_factory_can_disable_apply(tmp_path):
    from runtime.factory import build_agent
    from runtime.settings import Settings

    adopt_change(_prompt_change(), base=tmp_path / "evolve")

    class FakeLLM:
        model_name = "fake"

    cfg = Settings(
        ahr_dir=tmp_path,
        agents_path=tmp_path / "AGENTS.md",
        skills_dir=tmp_path / "skills",
        evolve_apply="off",
    )
    engine = build_agent(llm=FakeLLM(), tools=[], settings=cfg)
    assert "<evolved_harness>" not in engine.system_prompt
    assert engine.max_steps_hint is None