"""安全钩子系统 — HookPipeline, 内置钩子, HookDecision。

不涉及工具执行逻辑（见 runtime/core/executor.py）。
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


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


class ToolHook:
    def before(self, tool_name: str, args: dict[str, Any]) -> HookResult:
        return HookResult(HookDecision.ALLOW)

    @property
    def name(self) -> str:
        return self.__class__.__name__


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


__all__ = [
    "HookPipeline", "HookDecision", "HookResult",
    "DenyListHook", "RateLimitHook", "PlanModeHook", "AskModeHook", "SizeLimitHook",
    "ToolHook", "READ_ONLY_TOOLS",
]
