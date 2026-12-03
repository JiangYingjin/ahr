"""对照执行：同一任务跑 baseline vs candidate，产出 ProbeResult。

dry-run 只验证管线并给 baseline 打分；真实执行需要已配置的 LLM。
"""
from __future__ import annotations

import asyncio
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from runtime.events.recorder import load_events
from runtime.events.store import make_run_id
from runtime.evolve.models import HarnessChange, ProbeResult, RunScore


def score_events(events: list[dict[str, Any]], max_steps: int = 25) -> RunScore:
    """从事件流计算统一评分（dry-run 与真实执行共用）。

    success 判定：未达到 max_steps、有最终回答、且最后一次工具调用没有
    处于「失败后未恢复」状态。工具失败一次后换工具成功不算失败——
    这是探索的正常部分，不是任务失败。
    """
    main = [e for e in events if e.get("thread_id", "main") == "main"]
    llm = [e for e in main if e.get("type") == "llm_response"]
    tools = [e for e in main if e.get("type") == "tool_result"]
    turns = [e for e in main if e.get("type") == "turn_done"]

    tokens = 0
    for e in llm:
        usage = e.get("usage", {})
        tokens += int(usage.get("total_tokens", 0) or 0)
    duration = sum(float(e.get("total_duration_ms", 0.0) or 0.0) for e in turns)

    steps = len(llm)
    last_tool_failed = False
    for e in main:
        if e.get("type") == "tool_result":
            last_tool_failed = e.get("success", True) is False
        elif e.get("type") == "llm_response":
            last_tool_failed = False
    has_answer = bool(turns) or (bool(llm) and bool(llm[-1].get("content")))
    success = steps < max_steps and has_answer and not last_tool_failed

    return RunScore(
        success=success,
        steps=steps,
        tool_calls=len(tools),
        tokens=tokens,
        duration_ms=duration,
    )


def score_run_dir(run_dir: str | Path, max_steps: int = 25) -> RunScore:
    """对已有运行目录打分。"""
    events_path = Path(run_dir) / "events.jsonl"
    return score_events(load_events(str(events_path)), max_steps=max_steps)


def probe_dry_run(
    task: str,
    change: HarnessChange,
    baseline_run_dir: str | Path | None = None,
    max_steps: int = 25,
) -> ProbeResult:
    """dry-run：只校验 proposal 可应用、baseline 可评分，不调用 LLM。

    candidate 不做真实执行，因此 adopted 恒为 False；真实结论必须走
    ``probe_execute``。这样 CI 与离线演示不会产生费用。
    """
    baseline = (
        score_run_dir(baseline_run_dir, max_steps=max_steps)
        if baseline_run_dir
        else RunScore(success=False, steps=0, tool_calls=0, tokens=0, duration_ms=0.0)
    )
    return ProbeResult(
        task=task,
        baseline=baseline,
        candidate=RunScore(success=False, steps=0, tool_calls=0, tokens=0, duration_ms=0.0),
        adopted=False,
        evidence=f"dry-run: change={change.target}/{change.op} 未执行 candidate",
    )


def apply_change_to_runtime(runtime: Any, change: HarnessChange, max_steps: int = 25) -> int:
    """把改动应用到运行时实例，返回新的 max_steps。不改磁盘上的 skill/prompt 文件。

    skill 改动的候选态以 system_prompt 追加形式生效；采用后才由
    ``persist_change`` 写入 ~/.ahr/skills。
    """
    if change.target == "max_steps":
        return int(change.payload.get("to", max_steps))
    if change.target == "skill":
        text = str(change.payload.get("text", "")).strip()
        if text:
            runtime.system_prompt = f"{runtime.system_prompt}\n\n{text}"
        return max_steps
    if change.target in ("system_prompt", "tool_guidance"):
        text = str(change.payload.get("text", "")).strip()
        if text:
            runtime.system_prompt = f"{runtime.system_prompt}\n\n{text}"
        return max_steps
    raise ValueError(f"unknown editable target: {change.target}")


def persist_change(change: HarnessChange, skills_dir: Path | None = None) -> Path | None:
    """采用后的落盘：目前只处理 skill 改动（写 SKILL.md，旧版本备份到 .bak/）。

    system_prompt / tool_guidance / max_steps 属于运行配置，不写磁盘；
    调用方自行决定是否记录到配置。
    """
    if change.target != "skill":
        return None
    name = str(change.payload.get("skill_name") or change.payload.get("name") or "").strip()
    if not name:
        raise ValueError("skill 改动缺少 skill_name")
    from runtime.settings import settings
    base = skills_dir or settings.skills_dir
    target_dir = base / name
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "SKILL.md"
    if path.exists():
        bak = base / ".bak" / f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, bak)
    description = str(change.payload.get("description", f"Adopted from evolve change {change.change_id}"))
    body = str(change.payload.get("text", "")).strip()
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n", encoding="utf-8")
    return path


def probe_execute(
    task: str,
    change: HarnessChange,
    max_steps: int = 25,
    repeats: int = 1,
) -> ProbeResult:
    """真实对照：同一任务分别跑 baseline 与 candidate（需要 LLM 配置）。

    ``repeats`` > 1 时多次采样并聚合（多数成功 + 步数中位数），
    减少单次采样噪声对步数比较的影响。
    """
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session

    repeats = max(repeats, 1)
    baseline_scores: list[RunScore] = []
    for _ in range(repeats):
        rt = build_runtime(mode="yolo")
        run_id = make_run_id()
        asyncio.run(run_session(rt, task, run_id=run_id, verbose=False, log_file=False, max_steps=max_steps))
        baseline_scores.append(score_run_dir(_run_path(run_id), max_steps=max_steps))
    baseline = _aggregate(baseline_scores)

    candidate_scores: list[RunScore] = []
    candidate_steps = max_steps
    for _ in range(repeats):
        rt = build_runtime(mode="yolo")
        candidate_steps = apply_change_to_runtime(rt, change, max_steps=max_steps)
        run_id = make_run_id()
        asyncio.run(run_session(rt, task, run_id=run_id, verbose=False, log_file=False, max_steps=candidate_steps))
        candidate_scores.append(score_run_dir(_run_path(run_id), max_steps=candidate_steps))
    candidate = _aggregate(candidate_scores)

    adopted, evidence = _decide(baseline, candidate)
    if repeats > 1:
        evidence = f"{evidence}（repeats={repeats}，success {sum(s.success for s in baseline_scores)}/{repeats} vs {sum(s.success for s in candidate_scores)}/{repeats}）"
    if adopted:
        from runtime.evolve.apply import adopt_change
        record = adopt_change(change, evidence=evidence)
        evidence = f"{evidence}；已生效（applied log）"
        if record.get("skill_path"):
            evidence = f"{evidence}，skill 落盘 {record['skill_path']}"
    return ProbeResult(task=task, baseline=baseline, candidate=candidate, adopted=adopted, evidence=evidence)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _aggregate(scores: list[RunScore]) -> RunScore:
    """多次采样聚合：多数成功 + 步数/token/耗时取中位数。"""
    if not scores:
        return RunScore(success=False, steps=0, tool_calls=0, tokens=0, duration_ms=0.0)
    success = sum(1 for s in scores if s.success) * 2 > len(scores)
    return RunScore(
        success=success,
        steps=int(_median([s.steps for s in scores])),
        tool_calls=int(_median([s.tool_calls for s in scores])),
        tokens=int(_median([s.tokens for s in scores])),
        duration_ms=_median([s.duration_ms for s in scores]),
    )


def _run_path(run_id: str) -> Path:
    from runtime.settings import settings
    return settings.log_dir / run_id


def _decide(baseline: RunScore, candidate: RunScore) -> tuple[bool, str]:
    """对照判定：成功优先；都成功时比较成本；都失败则拒绝。"""
    if candidate.success and not baseline.success:
        return True, "candidate 成功、baseline 失败"
    if not candidate.success and baseline.success:
        return False, "candidate 失败、baseline 成功"
    if candidate.success and baseline.success:
        if candidate.steps < baseline.steps:
            return True, f"都成功，candidate 步数 {candidate.steps} < baseline {baseline.steps}（更省步数）"
        if candidate.steps <= baseline.steps * 1.2:
            return True, f"都成功，步数 {candidate.steps} vs {baseline.steps}（非劣）"
        return False, f"都成功但 candidate 步数 {candidate.steps} > baseline {baseline.steps} 的 1.2 倍"
    return False, "两者都失败，改动无效"