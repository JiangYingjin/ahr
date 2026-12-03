"""探索策略：决定 agent 在每一步如何花探索预算。

只决策「继续 / 并行 / 重试 / 换策略 / 停止」，不参与 LLM 推理。
设计见 docs/proposals/ahr/evolution/phase-2-replay-policy.md。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

ACTIONS = ("continue", "parallel", "retry", "switch", "stop")


@dataclass
class DecisionPoint:
    """从事件流还原的一个决策点。"""

    step: int
    state_digest: dict[str, Any]
    action_taken: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExplorationPolicy:
    """策略基类：按状态摘要决定探索动作。"""

    name: str = "base"

    def decide(self, state: dict[str, Any]) -> str:
        raise NotImplementedError


class FixedPolicy(ExplorationPolicy):
    """对照组：完全沿用历史动作。"""

    name = "fixed"

    def decide(self, state: dict[str, Any]) -> str:
        return str(state.get("suggested", "continue"))


class ConservativePolicy(ExplorationPolicy):
    """保守：失败两次即换策略；最后 20% 预算（至少 1 步）时收尾。"""

    name = "conservative"

    def decide(self, state: dict[str, Any]) -> str:
        remaining = int(state.get("remaining_steps", 0))
        max_steps = max(int(state.get("max_steps", 1)), 1)
        threshold = max(1, int(max_steps * 0.2))
        if int(state.get("consecutive_failures", 0)) >= 2:
            return "switch"
        if remaining <= threshold and int(state.get("tool_calls", 0)) > 0:
            return "stop"
        return "continue"


class AggressivePolicy(ExplorationPolicy):
    """激进：允许更多重试，优先并行，最后 10% 预算（至少 1 步）才收尾。"""

    name = "aggressive"

    def decide(self, state: dict[str, Any]) -> str:
        remaining = int(state.get("remaining_steps", 0))
        max_steps = max(int(state.get("max_steps", 1)), 1)
        threshold = max(1, int(max_steps * 0.1))
        if int(state.get("consecutive_failures", 0)) >= 3:
            return "switch"
        if remaining <= threshold and int(state.get("tool_calls", 0)) > 0:
            return "stop"
        if int(state.get("pending_parallel", 0)) > 1:
            return "parallel"
        return "continue"


_POLICIES: dict[str, type[ExplorationPolicy]] = {
    "fixed": FixedPolicy,
    "conservative": ConservativePolicy,
    "aggressive": AggressivePolicy,
}


def build_policy(name: str) -> ExplorationPolicy:
    cls = _POLICIES.get(name)
    if cls is None:
        raise ValueError(f"unknown policy: {name} (available: {', '.join(_POLICIES)})")
    return cls()


def available_policies() -> list[str]:
    return list(_POLICIES)