"""工具系统：执行器、安全钩子、注册表。

合并自 tools/executor.py + tools/hooks.py + tools/registry.py。
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from harness.core.types import AIMessage, ToolMessage, tool_from_info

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
    def before(self, tool_name: str, args: dict) -> HookResult:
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

    def before(self, tool_name: str, args: dict) -> HookResult:
        if tool_name not in ("run_bash", "run_python"):
            return HookResult(HookDecision.ALLOW)
        command = str(args.get("command", args.get("code", "")))
        for pattern, reason in self.DENY_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return HookResult(HookDecision.DENY, reason=reason, detail=f"DenyListHook: {reason}")
        return HookResult(HookDecision.ALLOW)


class SizeLimitHook(ToolHook):
    MAX_WRITE_BYTES = 1_000_000

    def before(self, tool_name: str, args: dict) -> HookResult:
        if tool_name == "write_file":
            content = args.get("content", "")
            if len(content) > self.MAX_WRITE_BYTES:
                return HookResult(HookDecision.DENY, detail=f"write exceeds {self.MAX_WRITE_BYTES}B limit")
        return HookResult(HookDecision.ALLOW)


class RateLimitHook(ToolHook):
    def __init__(self, max_calls: int = 20, window_sec: float = 60.0):
        self.max_calls = max_calls
        self.window_sec = window_sec
        self._history: dict[str, list[float]] = {}

    def before(self, tool_name: str, args: dict) -> HookResult:
        now = time.time()
        history = self._history.setdefault(tool_name, [])
        history[:] = [t for t in history if now - t < self.window_sec]
        if len(history) >= self.max_calls:
            return HookResult(HookDecision.DENY, reason=f"rate limit: {self.max_calls}/{self.window_sec}s",
                              detail=f"Tool '{tool_name}' called {len(history)} times in {self.window_sec}s window")
        history.append(now)
        return HookResult(HookDecision.ALLOW)


READ_ONLY_TOOLS = {"read_file", "list_directory", "web_search", "web_fetch"}


class PlanModeHook(ToolHook):
    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def before(self, tool_name: str, args: dict) -> HookResult:
        if not self.enabled or tool_name in READ_ONLY_TOOLS:
            return HookResult(HookDecision.ALLOW)
        return HookResult(HookDecision.DENY, reason="plan mode: read-only",
                          detail=f"blocked in plan (read-only) mode")


class AskModeHook(ToolHook):
    def __init__(self, enabled: bool = False, run_dir: str = ""):
        self.enabled = enabled
        self.run_dir = run_dir

    def before(self, tool_name: str, args: dict) -> HookResult:
        if not self.enabled or tool_name in READ_ONLY_TOOLS:
            return HookResult(HookDecision.ALLOW)
        return HookResult(HookDecision.ASK, call_id=secrets.token_hex(8), detail=f"needs approval: {tool_name}")


# ── 钩子管道 ──────────────────────────────────────────────


class HookPipeline:
    def __init__(self):
        self._hooks: list[ToolHook] = []
        self._audit: list[dict] = []

    def register(self, hook: ToolHook):
        self._hooks.append(hook)

    def run_before(self, tool_name: str, args: dict) -> HookResult:
        for hook in self._hooks:
            result = hook.before(tool_name, args)
            self._audit.append({"hook": hook.name, "tool": tool_name, "decision": result.decision.value, "ts": time.time()})
            if result.decision in (HookDecision.DENY, HookDecision.ASK):
                return result
        return HookResult(HookDecision.ALLOW)


# ── 工具注册表 ────────────────────────────────────────────


BUILTIN_TOOLS: list[Callable] = []


def _init_builtins():
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_bash
    BUILTIN_TOOLS.extend([read_file, write_file, list_directory, run_bash])


class ToolRegistry:
    def __init__(self):
        if not BUILTIN_TOOLS:
            _init_builtins()
        self._tools: dict[str, Callable] = {t.name: t for t in BUILTIN_TOOLS}

    def register(self, fn: Callable):
        self._tools[fn.name] = fn

    def get(self, name: str) -> Callable | None:
        return self._tools.get(name)

    def all(self) -> list[Callable]:
        return list(self._tools.values())

    def api_schemas(self) -> list[dict]:
        return [tool_from_info({"name": t.name, "description": t.description, "args_schema": t.args_schema, "func": t})
                for t in self._tools.values()]


# ── 工具调用 ──────────────────────────────────────────────


class ToolCall:
    def __init__(self, name: str, args: dict, id: str):
        self.name = name; self.args = args; self.id = id


class ToolExecutor:
    def __init__(self, tools: list, max_retries: int = 2, hooks: HookPipeline | None = None):
        self._tools = {t.name: t for t in tools}
        self.max_retries = max_retries
        self.hooks = hooks or HookPipeline()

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

    def _run(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if not tool:
            return f"Tool '{call.name}' not found. Available: {list(self._tools.keys())}"
        for attempt in range(1 + self.max_retries):
            try:
                if attempt > 0:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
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

    def has_tool_calls(self, message) -> bool:
        return isinstance(message, AIMessage) and bool(getattr(message, "tool_calls", None))


__all__ = [
    "ToolExecutor", "ToolCall", "ToolRegistry",
    "HookPipeline", "HookDecision", "HookResult",
    "DenyListHook", "RateLimitHook", "PlanModeHook", "AskModeHook", "SizeLimitHook",
    "ToolHook", "READ_ONLY_TOOLS", "BUILTIN_TOOLS",
]
