"""失败信号提取：events.jsonl → list[FailureSignal]。

纯规则、零网络、零 LLM，保证离线与 CI 可跑。
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from runtime.events.recorder import load_events
from runtime.evolve.models import FailureSignal

_LOOP_THRESHOLD = 3


def _signature(tool_call: dict[str, Any]) -> str:
    """工具调用签名：名称 + 规范化参数。"""
    name = tool_call.get("name", "")
    args = tool_call.get("args", {})
    try:
        args_text = json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        args_text = str(args)
    return f"{name}:{args_text}"


def _main_events(events: list[dict[str, Any]], thread_id: str = "main") -> list[dict[str, Any]]:
    return [e for e in events if e.get("thread_id", "main") == thread_id]


def analyze_events(
    events: list[dict[str, Any]],
    run_id: str = "",
    max_steps: int = 25,
) -> list[FailureSignal]:
    """从事件列表提取失败信号。

    规则优先级与语义：
    1. loop：同一工具 + 相同参数连续出现 >= 3 次；
    2. max_steps：main 线程 LLM 调用数达到 max_steps，且最后一步仍在请求工具；
    3. tool_error：工具返回 success=False；
    4. no_output：没有任何工具结果，且最后一次 LLM 响应为空。
    """
    main = _main_events(events)
    signals: list[FailureSignal] = []

    llm_steps = 1
    last_sig: str = ""
    streak: int = 0
    max_streak: int = 0
    max_streak_tool: str = ""
    max_streak_step: int = 0
    last_llm: dict[str, Any] | None = None
    tool_results = 0

    for event in main:
        etype = event.get("type", "")
        if etype == "llm_response":
            last_llm = event
            for tc in event.get("tool_calls", []):
                sig = _signature(tc)
                if sig == last_sig:
                    streak += 1
                else:
                    last_sig = sig
                    streak = 1
                if streak > max_streak:
                    max_streak = streak
                    max_streak_tool = tc.get("name", "")
                    max_streak_step = llm_steps
            llm_steps += 1
        elif etype == "tool_result":
            tool_results += 1
            if event.get("success", True) is False:
                signals.append(FailureSignal(
                    run_id=run_id,
                    kind="tool_error",
                    step=max(llm_steps - 1, 1),
                    tool=event.get("tool", ""),
                    detail=str(event.get("content", ""))[:200],
                ))

    if max_streak >= _LOOP_THRESHOLD:
        signals.append(FailureSignal(
            run_id=run_id,
            kind="loop",
            step=max_streak_step,
            tool=max_streak_tool,
            detail=f"同一工具调用连续 {max_streak} 次",
        ))

    llm_count = llm_steps - 1
    if last_llm is not None and llm_count >= max_steps and last_llm.get("tool_calls"):
        signals.append(FailureSignal(
            run_id=run_id,
            kind="max_steps",
            step=llm_count,
            detail=f"达到 max_steps={max_steps} 时仍在请求工具",
        ))

    if last_llm is not None and tool_results == 0 and not last_llm.get("content"):
        signals.append(FailureSignal(
            run_id=run_id,
            kind="no_output",
            step=llm_count,
            detail="没有工具结果，最后一次 LLM 响应为空",
        ))

    # 同一工具错误过多时合并提示，避免 library 里全是重复条目
    error_counts = Counter(s.tool for s in signals if s.kind == "tool_error")
    for tool, count in error_counts.items():
        if count >= 3:
            signals.append(FailureSignal(
                run_id=run_id,
                kind="tool_error",
                step=0,
                tool=tool,
                detail=f"{tool} 累计失败 {count} 次，可能是工具能力/参数问题",
            ))

    return signals


def analyze_run(events_path: str, max_steps: int = 25) -> list[FailureSignal]:
    """从 events.jsonl 路径提取失败信号。"""
    run_id = events_path.rstrip("/").split("/")[-2] if events_path.endswith("events.jsonl") else ""
    return analyze_events(load_events(events_path), run_id=run_id, max_steps=max_steps)