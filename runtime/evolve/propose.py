"""改动提案：FailureSignal → HarnessChange（规则模板）。

可编辑面白名单：只允许 prompt / skill / tool_guidance / max_steps，
不生成源码改动。LLM 提案模式留待后续（需要人工确认，默认关闭）。
"""
from __future__ import annotations

import uuid
from datetime import datetime

from runtime.evolve.models import FailureSignal, HarnessChange

EDITABLE_TARGETS = {"system_prompt", "skill", "tool_guidance", "max_steps"}

_PRIORITY = {"loop": 0, "max_steps": 1, "tool_error": 2, "no_output": 3}


def _new_change_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"chg-{stamp}-{uuid.uuid4().hex[:4]}"


def _pick_signal(signals: list[FailureSignal]) -> FailureSignal | None:
    if not signals:
        return None
    return sorted(signals, key=lambda s: _PRIORITY.get(s.kind, 99))[0]


def propose_change(
    signals: list[FailureSignal],
    domain: str = "general",
    max_steps: int = 25,
) -> HarnessChange | None:
    """根据信号生成一个最小改动；无信号时返回 None。"""
    signal = _pick_signal(signals)
    if signal is None:
        return None

    if signal.kind == "loop":
        return HarnessChange(
            change_id=_new_change_id(),
            target="system_prompt",
            op="add",
            payload={
                "section": "strategy",
                "text": (
                    "If the same tool call with the same arguments fails twice, "
                    "stop retrying and switch strategy: change the arguments, "
                    "use a different tool, or report what is blocking you."
                ),
            },
            rationale=f"检测到循环调用（{signal.tool}，step {signal.step}）",
            domain=domain,
        )

    if signal.kind == "max_steps":
        return HarnessChange(
            change_id=_new_change_id(),
            target="max_steps",
            op="replace",
            payload={"from": max_steps, "to": max_steps + 10},
            rationale=f"达到 max_steps={max_steps} 仍未完成，先给一次更宽的预算验证是否预算问题",
            domain=domain,
        )

    if signal.kind == "tool_error":
        tool = signal.tool or "tool"
        return HarnessChange(
            change_id=_new_change_id(),
            target="tool_guidance",
            op="add",
            payload={
                "tool": tool,
                "text": (
                    f"Before calling {tool}, check its arguments and the expected output format. "
                    f"If it fails, read the error message and adjust once before switching tools."
                ),
            },
            rationale=f"{tool} 返回失败：{signal.detail[:120]}",
            domain=domain,
        )

    if signal.kind == "no_output":
        return HarnessChange(
            change_id=_new_change_id(),
            target="system_prompt",
            op="add",
            payload={
                "section": "answer",
                "text": (
                    "Always finish with a concrete final answer or artifact. "
                    "If you cannot complete the task, state what is missing instead of ending silently."
                ),
            },
            rationale="运行结束但没有产出或最终回答",
            domain=domain,
        )

    return None


def summarize_signals(signals: list[FailureSignal]) -> str:
    """把信号压成一行摘要，供 CLI 与 rationale 使用。"""
    if not signals:
        return "无失败信号"
    counts: dict[str, int] = {}
    for s in signals:
        counts[s.kind] = counts.get(s.kind, 0) + 1
    parts = [f"{k}×{v}" for k, v in sorted(counts.items())]
    return ", ".join(parts)