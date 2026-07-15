"""工具系统：执行器、安全钩子、注册表。

合并自 tools/executor.py + tools/hooks.py + tools/registry.py。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
import traceback
import uuid
from dataclasses import dataclass, field
from enum import Enum
from inspect import iscoroutinefunction
from pathlib import Path
from typing import Any, Callable, Optional

from runtime.core.types import AIMessage, ToolInfo, ToolMessage

# ── Hook 枚举与结果 ───────────────────────────────────────


class HookDecision(Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass
class HookResult:
    decision: HookDecision
    reason: str = ""
    detail: str = ""
    call_id: str = ""


# ── 钩子基类 ──────────────────────────────────────────────


class ToolHook:
    def before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        return HookResult(HookDecision.ALLOW)

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ── 内置钩子 ──────────────────────────────────────────────


class DenyListHook(ToolHook):
    DENY_PATTERNS: list[tuple[str, str]] = [
        (r"rm\s+-rf?\s+/", "rm -rf /"),
        (r"rm\s+-rf?\s+~", "rm -rf ~"),
        (r"rm\s+-rf?\s+/etc", "rm -rf /etc"),
        (r"sudo\s", "sudo"),
        (r"shutdown", "shutdown"),
        (r"reboot", "reboot"),
        (r"mkfs", "mkfs"),
        (r"dd\s+if=", "dd if="),
        (r">\s*/dev/sd", "> /dev/sda"),
        (r"chmod\s+777", "chmod 777"),
        (r":\(\)\s*\{", "fork bomb"),
        (r"wget\s+.*\||curl\s+.*\|", "pipe from network"),
    ]

    def before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        if tool_name not in ("run_bash", "run_python"):
            return HookResult(HookDecision.ALLOW)
        command = str(args.get("command", args.get("code", "")))
        for pattern, reason in self.DENY_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return HookResult(HookDecision.DENY, reason=reason, detail=f"DenyListHook: {reason}")
        return HookResult(HookDecision.ALLOW)


class SizeLimitHook(ToolHook):
    MAX_WRITE_BYTES: int = 1_000_000

    def before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        if tool_name == "write_file":
            content = args.get("content", "")
            if len(content) > self.MAX_WRITE_BYTES:
                return HookResult(HookDecision.DENY, detail=f"write exceeds {self.MAX_WRITE_BYTES}B limit")
        return HookResult(HookDecision.ALLOW)


class RateLimitHook(ToolHook):
    def __init__(self, max_calls: int = 20, window_sec: float = 60.0) -> None:
        self.max_calls: int = max_calls
        self.window_sec: float = window_sec
        self._history: dict[str, list[float]] = {}

    def before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        now = time.time()
        history = self._history.setdefault(tool_name, [])
        history[:] = [t for t in history if now - t < self.window_sec]
        if len(history) >= self.max_calls:
            return HookResult(HookDecision.DENY, reason=f"rate limit: {self.max_calls}/{self.window_sec}s",
                              detail=f"Tool '{tool_name}' called {len(history)} times in {self.window_sec}s window")
        history.append(now)
        return HookResult(HookDecision.ALLOW)


READ_ONLY_TOOLS: set[str] = {"read_file", "list_directory", "web_search", "web_fetch"}


class PlanModeHook(ToolHook):
    def __init__(self, enabled: bool = False) -> None:
        self.enabled: bool = enabled

    def before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        if not self.enabled or tool_name in READ_ONLY_TOOLS:
            return HookResult(HookDecision.ALLOW)
        return HookResult(HookDecision.DENY, reason="plan mode: read-only",
                          detail=f"blocked in plan (read-only) mode")


class AskModeHook(ToolHook):
    def __init__(self, enabled: bool = False, run_dir: str = "") -> None:
        self.enabled: bool = enabled
        self.run_dir: str = run_dir

    def before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        if not self.enabled or tool_name in READ_ONLY_TOOLS:
            return HookResult(HookDecision.ALLOW)
        return HookResult(HookDecision.ASK, call_id=secrets.token_hex(8), detail=f"needs approval: {tool_name}")


# ── 钩子管道 ──────────────────────────────────────────────


class HookPipeline:
    def __init__(self) -> None:
        self._hooks: list[ToolHook] = []
        self._audit: list[dict[str, Any]] = []

    def register(self, hook: ToolHook) -> None:
        self._hooks.append(hook)

    def run_before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        for hook in self._hooks:
            result = hook.before(tool_name, args)
            self._audit.append({"hook": hook.name, "tool": tool_name, "decision": result.decision.value, "ts": time.time()})
            if result.decision in (HookDecision.DENY, HookDecision.ASK):
                return result
        return HookResult(HookDecision.ALLOW)


# ── 工具调用 ──────────────────────────────────────────────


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

    def parse_calls(self, message: AIMessage) -> list[ToolCall]:
        if not hasattr(message, "tool_calls") or not message.tool_calls:
            return []
        return [ToolCall(name=tc["name"], args=tc.get("args", {}), id=tc.get("id", f"call_{i}"))
                for i, tc in enumerate(message.tool_calls)]

    def execute(self, call: ToolCall) -> str:
        hook_result = self.hooks.run_before(call.name, call.args)
        if hook_result.decision == HookDecision.DENY:
            return f"[Denied] {hook_result.detail}"
        if hook_result.decision == HookDecision.ASK:
            return self._ask_and_wait(call, hook_result)
        return self._run(call)

    async def aexecute(self, call: ToolCall) -> str:
        """异步执行工具：async 工具直接 await，sync 工具 fallback to_thread。"""
        hook_result = self.hooks.run_before(call.name, call.args)
        if hook_result.decision == HookDecision.DENY:
            return f"[Denied] {hook_result.detail}"
        if hook_result.decision == HookDecision.ASK:
            return self._ask_and_wait(call, hook_result)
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

    def _ask_and_wait(self, call: ToolCall, hook_result: HookResult) -> str:
        run_dir = self._find_ask_run_dir()
        pending_dir = Path(run_dir) / "pending"
        pending_dir.mkdir(parents=True, exist_ok=True)
        cid = hook_result.call_id or secrets.token_hex(8)
        (pending_dir / f"{cid}.json").write_text(json.dumps(
            {"call_id": cid, "tool": call.name, "args": call.args, "ts": time.time()}, ensure_ascii=False))
        decision_file = pending_dir / f"{cid}.decision"
        deadline = time.time() + 300
        while time.time() < deadline:
            if decision_file.exists():
                decision = json.loads(decision_file.read_text())
                decision_file.unlink()
                if decision.get("decision") == "reject":
                    return f"[Rejected] {decision.get('feedback', 'rejected')}"
                return self._run(call)
            time.sleep(1)
        return "[Timeout] Approval timed out (300s)"

    def _find_ask_run_dir(self) -> str:
        for h in getattr(self.hooks, '_hooks', []):
            if hasattr(h, 'run_dir') and h.run_dir:
                return h.run_dir
        default = os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs"))
        try:
            dirs = sorted(Path(default).iterdir(), reverse=True)
            if dirs:
                return str(dirs[0])
        except Exception:
            pass
        return default

    def to_tool_messages(self, message: AIMessage) -> list[ToolMessage]:
        return [ToolMessage(content=self.execute(c), tool_call_id=c.id, name=c.name)
                for c in self.parse_calls(message)]

    def has_tool_calls(self, message: AIMessage) -> bool:
        return isinstance(message, AIMessage) and bool(getattr(message, "tool_calls", None))


__all__ = [
    "ToolExecutor", "ToolCall",
    "HookPipeline", "HookDecision", "HookResult",
    "DenyListHook", "RateLimitHook", "PlanModeHook", "AskModeHook", "SizeLimitHook",
    "ToolHook", "READ_ONLY_TOOLS", "truncate",
]


def truncate(content: str, tool: str = "", tool_call_id: str = "",
             max_lines: int = 2000, max_bytes: int = 50 * 1024) -> str:
    """超限输出写入磁盘，返回头尾预览 + 路径引用。"""
    lines = content.split("\n")
    if len(lines) <= max_lines and len(content.encode("utf-8")) <= max_bytes:
        return content
    store = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr"))) / "tool-output"
    store.mkdir(parents=True, exist_ok=True)
    fp = store / f"{uuid.uuid4().hex[:16]}.txt"
    fp.write_text(content, encoding="utf-8")
    hl = max(1, max_lines // 2)
    head = "\n".join(lines[:hl])
    tail = "\n".join(lines[-hl:]) if hl * 2 < len(lines) else ""
    marker = f"\n\n... output truncated ({len(lines)} lines, {len(content.encode('utf-8'))} bytes); full content at {fp.resolve()} ...\n\n"
    return f"{head}{marker}{tail}" if tail else f"{head}{marker}"
