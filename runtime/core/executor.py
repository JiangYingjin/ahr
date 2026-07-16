"""工具执行引擎 — ToolCall, ToolExecutor, truncate。

执行工具调用、解析工具调用、超限截断。审批逻辑委托给 HookPipeline。
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
import uuid
from inspect import iscoroutinefunction
from pathlib import Path
from typing import Any

from runtime.core.types import AssistantMessage, ToolInfo, ToolMessage
from runtime.settings import settings
from runtime.toolkit import HookPipeline, HookDecision, HookResult


class ToolCall:
    def __init__(self, name: str, args: dict[str, Any], id: str) -> None:
        self.name: str = name
        self.args: dict[str, Any] = args
        self.id: str = id


class ToolExecutor:
    def __init__(self, tools: list[ToolInfo], max_retries: int = 2, hooks: HookPipeline | None = None) -> None:
        self._tools: dict[str, ToolInfo] = {t.name: t for t in tools}
        self.max_retries: int = max_retries
        self.hooks: HookPipeline = hooks or HookPipeline()

    def parse_calls(self, message: AssistantMessage) -> list[ToolCall]:
        if not hasattr(message, "tool_calls") or not message.tool_calls:
            return []
        return [ToolCall(name=tc["name"], args=tc.get("args", {}), id=tc.get("id", f"call_{i}"))
                for i, tc in enumerate(message.tool_calls)]

    async def aexecute(self, call: ToolCall) -> str:
        hook_result = self.hooks.run_before(call.name, call.args)
        if hook_result.decision == HookDecision.DENY:
            return f"[Denied] {hook_result.detail}"
        if hook_result.decision == HookDecision.ASK:
            approved, msg = self.hooks.wait_for_decision(hook_result.call_id, call.name, call.args)
            if not approved:
                return msg
        return await self._arun(call)

    async def _arun(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if not tool:
            return f"Tool '{call.name}' not found. Available: {list(self._tools.keys())}"
        last_error: str = ""
        for attempt in range(1 + self.max_retries):
            try:
                if attempt > 0:
                    await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                fn = tool._info.get("func") if hasattr(tool, "_info") else None
                if fn and iscoroutinefunction(fn):
                    result = await fn(**call.args)
                else:
                    result = await asyncio.to_thread(tool.invoke, call.args)
                return str(result) if not isinstance(result, str) else result
            except Exception as e:
                last_error = f"Attempt {attempt + 1}/{1 + self.max_retries} failed: {e}\n{traceback.format_exc()[:500]}"
        return f"Error: {last_error}"

    def _run(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if not tool:
            return f"Tool '{call.name}' not found. Available: {list(self._tools.keys())}"
        fn = tool._info.get("func") if hasattr(tool, "_info") else None
        last_error: str = ""
        for attempt in range(1 + self.max_retries):
            try:
                if attempt > 0:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                if fn and iscoroutinefunction(fn):
                    result = asyncio.run(fn(**call.args))
                else:
                    result = tool.invoke(call.args)
                return str(result) if not isinstance(result, str) else result
            except Exception as e:
                last_error = f"Attempt {attempt + 1}/{1 + self.max_retries} failed: {e}\n{traceback.format_exc()[:500]}"
        return f"Error: {last_error}"

    def to_tool_messages(self, message: AssistantMessage) -> list[ToolMessage]:
        return [ToolMessage(content=asyncio.run(self.aexecute(c)), tool_call_id=c.id, name=c.name)
                for c in self.parse_calls(message)]

    def has_tool_calls(self, message: AssistantMessage) -> bool:
        return isinstance(message, AssistantMessage) and bool(getattr(message, "tool_calls", None))


def truncate(content: str, tool: str = "", tool_call_id: str = "",
             max_lines: int = 2000, max_bytes: int = 50 * 1024) -> str:
    lines = content.split("\n")
    if len(lines) <= max_lines and len(content.encode("utf-8")) <= max_bytes:
        return content
    store = settings.log_dir.parent / "tool-output"
    store.mkdir(parents=True, exist_ok=True)
    fp = store / f"{uuid.uuid4().hex[:16]}.txt"
    fp.write_text(content, encoding="utf-8")
    hl = max(1, max_lines // 2)
    head = "\n".join(lines[:hl])
    tail = "\n".join(lines[-hl:]) if hl * 2 < len(lines) else ""
    marker = f"\n\n... output truncated ({len(lines)} lines, {len(content.encode('utf-8'))} bytes); full content at {fp.resolve()} ...\n\n"
    return f"{head}{marker}{tail}" if tail else f"{head}{marker}"
