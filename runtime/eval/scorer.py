"""运行结果评分：效率指标 + 失败分类。

失败分类是启发式的，目的不是「精确归因」，而是让报告能回答
「这次失败是模型规划错了、预算不够、工具坏了，还是网络问题」。
分类规则写进 roadmap 的对照协议，外部可复现。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from runtime.eval.assertions import AssertionResult, task_passed
from runtime.evolve.probe import score_events
from runtime.evolve.models import RunScore

FAILURE_KINDS: tuple[str, ...] = ("planning", "execution", "tool", "network")

_NETWORK_MARKERS: tuple[str, ...] = (
    "ConnectError",
    "Connection error",
    "Connection refused",
    "Connection reset",
    "ReadTimeout",
    "ConnectTimeout",
    "timed out after",
    "Name or service not known",
    "Temporary failure in name resolution",
    "SSL",
    "429",
    "502",
    "503 Bad Gateway",
    "504",
)


@dataclass(frozen=True)
class FailureInfo:
    kind: str
    detail: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "detail": self.detail}


@dataclass(frozen=True)
class TaskOutcome:
    """一次采样（一个 repeat）的完整结果。"""

    run_id: str
    score: RunScore
    passed: bool
    assertion_results: list[AssertionResult]
    failure: FailureInfo | None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "passed": self.passed,
            "score": self.score.to_dict(),
            "failure": self.failure.to_dict() if self.failure else None,
            "assertions": [r.to_dict() for r in self.assertion_results],
        }


def _main(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("thread_id", "main") == "main"]


def network_signals(events: list[dict[str, Any]]) -> list[str]:
    """从工具输出里找网络类错误（只做子串匹配，不做语义判断）。"""
    hits: list[str] = []
    for e in _main(events):
        if e.get("type") != "tool_result":
            continue
        content = str(e.get("content", ""))
        for marker in _NETWORK_MARKERS:
            if marker in content:
                hits.append(f"{e.get('tool', '?')}: {marker}")
                break
    return hits


def tool_error_count(events: list[dict[str, Any]]) -> int:
    return sum(1 for e in _main(events) if e.get("type") == "tool_result" and e.get("success", True) is False)


def has_final_answer(events: list[dict[str, Any]]) -> bool:
    llm = [e for e in _main(events) if e.get("type") == "llm_response"]
    return bool(llm) and bool(str(llm[-1].get("content", "")).strip())


def classify_failure(
    events: list[dict[str, Any]],
    score: RunScore,
    assertion_results: list[AssertionResult],
    max_steps: int,
) -> FailureInfo | None:
    """断言全过 → None；否则按 network > execution > tool > planning 归因。"""
    if task_passed(assertion_results):
        return None

    failed = [r for r in assertion_results if not r.ok]
    first = failed[0]
    failed_desc = f"{first.assertion.type}({first.assertion.path or first.assertion.command}): {first.detail}"

    net = network_signals(events)
    if net:
        return FailureInfo("network", f"{len(net)} 次网络类错误，例如 {net[0]}")

    if score.steps >= max_steps or not has_final_answer(events):
        return FailureInfo("execution", f"步数 {score.steps}/{max_steps}，未形成最终回答；断言失败: {failed_desc}")

    errors = tool_error_count(events)
    if errors >= 2:
        return FailureInfo("tool", f"{errors} 次工具失败；断言失败: {failed_desc}")

    return FailureInfo("planning", f"有最终回答但产物不符: {failed_desc}")


def score_task_run(
    events: list[dict[str, Any]],
    assertion_results: list[AssertionResult],
    max_steps: int,
) -> tuple[RunScore, bool, FailureInfo | None]:
    """一次采样的统一评分：效率指标 + 断言通过 + 失败分类。"""
    score = score_events(events, max_steps=max_steps)
    passed = task_passed(assertion_results)
    failure = classify_failure(events, score, assertion_results, max_steps)
    return score, passed, failure