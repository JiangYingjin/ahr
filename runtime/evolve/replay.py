"""历史轨迹回放：events.jsonl → DecisionPoint → 策略对比。

限制（必须保留）：回放只能评估决策层差异，无法改变历史中 LLM 的输出；
离线结果只用于筛候选，最终以在线 holdout 为准。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from runtime.events.recorder import load_events
from runtime.evolve.policy import DecisionPoint, ExplorationPolicy
from runtime.evolve.probe import score_events


@dataclass
class ReplayResult:
    policy: str
    run_id: str
    simulated_steps: int
    saved_steps: int
    decision_diffs: int
    simulated_success: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_decisions(events: list[dict[str, Any]], max_steps: int = 25) -> list[DecisionPoint]:
    """从 main 线程事件还原决策点。"""
    main = [e for e in events if e.get("thread_id", "main") == "main"]
    decisions: list[DecisionPoint] = []
    step = 0
    consecutive_failures = 0
    total_failures = 0
    tool_calls = 0
    last_tool = ""
    last_failed = False

    for event in main:
        etype = event.get("type", "")
        if etype == "tool_result":
            tool_calls += 1
            ok = event.get("success", True) is not False
            if ok:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                total_failures += 1
            last_tool = event.get("tool", "")
            last_failed = not ok
            continue
        if etype != "llm_response":
            continue

        step += 1
        calls = event.get("tool_calls", [])
        if not calls:
            action = "stop"
        elif len(calls) > 1:
            action = "parallel"
        elif last_failed and calls[0].get("name", "") == last_tool:
            action = "retry"
        else:
            action = "continue"

        decisions.append(DecisionPoint(
            step=step,
            state_digest={
                "step": step,
                "max_steps": max_steps,
                "remaining_steps": max(0, max_steps - step),
                "consecutive_failures": consecutive_failures,
                "total_failures": total_failures,
                "tool_calls": tool_calls,
                "pending_parallel": len(calls),
                "suggested": action,
            },
            action_taken=action,
        ))
    return decisions


def replay(
    policy: ExplorationPolicy,
    decisions: list[DecisionPoint],
    outcome: bool,
    run_id: str = "",
) -> ReplayResult:
    """按策略重放决策序列，统计模拟步数、提前停止与决策差异。"""
    simulated = 0
    diffs = 0
    note = ""
    for d in decisions:
        action = policy.decide(d.state_digest)
        simulated += 1
        if action != d.action_taken:
            diffs += 1
        if action == "stop" and simulated < len(decisions):
            note = "提前停止：可能丢失后续结果，需在线验证"
            break
    saved = len(decisions) - simulated
    return ReplayResult(
        policy=policy.name,
        run_id=run_id,
        simulated_steps=simulated,
        saved_steps=saved,
        decision_diffs=diffs,
        simulated_success=outcome,
        note=note,
    )


def _run_outcome(events: list[dict[str, Any]], max_steps: int) -> bool:
    return score_events(events, max_steps=max_steps).success


def compare(
    policies: list[ExplorationPolicy],
    run_paths: list[str],
    max_steps: int = 25,
) -> str:
    """批量回放并返回 markdown 对比表。"""
    results: list[ReplayResult] = []
    for path in run_paths:
        events = load_events(path)
        decisions = extract_decisions(events, max_steps=max_steps)
        outcome = _run_outcome(events, max_steps)
        run_id = Path(path).parent.name
        for policy in policies:
            results.append(replay(policy, decisions, outcome, run_id=run_id))
    return format_report(results)


def format_report(results: list[ReplayResult]) -> str:
    """把回放结果汇总成 markdown 表（按策略聚合）。"""
    if not results:
        return "无回放结果"
    by_policy: dict[str, list[ReplayResult]] = {}
    for r in results:
        by_policy.setdefault(r.policy, []).append(r)

    lines = [
        "| policy | runs | avg simulated steps | total saved steps | decision diffs | early stops |",
        "|--------|------|---------------------|-------------------|----------------|-------------|",
    ]
    for policy, rows in sorted(by_policy.items()):
        n = len(rows)
        avg_steps = sum(r.simulated_steps for r in rows) / n
        saved = sum(r.saved_steps for r in rows)
        diffs = sum(r.decision_diffs for r in rows)
        early = sum(1 for r in rows if r.note)
        lines.append(f"| {policy} | {n} | {avg_steps:.1f} | {saved} | {diffs} | {early} |")
    lines.append("")
    lines.append("> 离线回放只比较决策层差异，模拟成功沿用历史结果标签；结论需在线 holdout 验证。")
    return "\n".join(lines)


def compare_structured(
    policies: list[ExplorationPolicy],
    run_paths: list[str],
    max_steps: int = 25,
) -> list[dict[str, Any]]:
    """结构化对比结果，供 --json 输出。"""
    results: list[ReplayResult] = []
    for path in run_paths:
        events = load_events(path)
        decisions = extract_decisions(events, max_steps=max_steps)
        outcome = _run_outcome(events, max_steps)
        run_id = Path(path).parent.name
        for policy in policies:
            results.append(replay(policy, decisions, outcome, run_id=run_id))
    return [r.to_dict() for r in results]