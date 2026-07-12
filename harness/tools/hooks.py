"""Tool Hook Pipeline — pre-execution hooks for security, audit, and rate limiting.

Design:
  Each hook implements `before(tool_name, args) → HookResult`.
  The HookPipeline runs all registered hooks in order.
  Any DENY result short-circuits and prevents execution.

Inspired by Claude Code's PreToolUse hook system (learn-claude-code s04).
"""

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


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
    """Base class for tool execution hooks. Override `before()`."""

    def before(self, tool_name: str, args: dict) -> HookResult:
        return HookResult(HookDecision.ALLOW)

    @property
    def name(self) -> str:
        return self.__class__.__name__


class HookPipeline:
    """Orchestrates a chain of ToolHook instances."""

    def __init__(self):
        self._hooks: list[ToolHook] = []
        self._audit: list[dict] = []

    def register(self, hook: ToolHook):
        self._hooks.append(hook)

    def run_before(self, tool_name: str, args: dict) -> HookResult:
        for hook in self._hooks:
            result = hook.before(tool_name, args)
            self._audit.append({
                "hook": hook.name,
                "tool": tool_name,
                "decision": result.decision.value,
                "reason": result.reason,
                "ts": time.time(),
            })
            if result.decision == HookDecision.DENY:
                return result
            if result.decision == HookDecision.ASK:
                return result
        return HookResult(HookDecision.ALLOW)

    @property
    def audit_log(self) -> list[dict]:
        return list(self._audit)


# ── Built-in Hooks ──────────────────────────────────────────────


class DenyListHook(ToolHook):
    """Blocks dangerous shell commands before execution.

    Matches tool name + command text against a hard-coded deny list.
    Analogous to Claude Code's hard deny rules (learn-claude-code s03).
    """

    DENY_PATTERNS: list[tuple[str, str]] = [
        (r"rm\s+-rf?\s+/", "rm -rf / (filesystem destruction)"),
        (r"rm\s+-rf?\s+~", "rm -rf ~ (home directory)"),
        (r"rm\s+-rf?\s+/etc", "rm -rf /etc (system config)"),
        (r"sudo\s", "sudo (privilege escalation)"),
        (r"shutdown", "shutdown (system control)"),
        (r"reboot", "reboot (system control)"),
        (r"mkfs", "mkfs (filesystem destruction)"),
        (r"dd\s+if=", "dd if= (raw disk write)"),
        (r">\s*/dev/sd", "> /dev/sda (raw disk write)"),
        (r"chmod\s+777", "chmod 777 (insecure permissions)"),
        (r":\(\)\s*\{", "fork bomb"),
        (r"wget\s+.*\||curl\s+.*\|", "pipe from network to shell"),
    ]

    def before(self, tool_name: str, args: dict) -> HookResult:
        if tool_name not in ("run_bash", "run_python"):
            return HookResult(HookDecision.ALLOW)
        command = str(args.get("command", args.get("code", "")))
        for pattern, reason in self.DENY_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return HookResult(HookDecision.DENY, reason=reason, detail=f"DenyListHook matched: {reason}")
        return HookResult(HookDecision.ALLOW)


class SizeLimitHook(ToolHook):
    """Limits output size for file write operations."""

    MAX_WRITE_BYTES = 1_000_000  # 1MB

    def before(self, tool_name: str, args: dict) -> HookResult:
        if tool_name == "write_file":
            content = args.get("content", "")
            if len(content) > self.MAX_WRITE_BYTES:
                return HookResult(
                    HookDecision.DENY,
                    reason=f"write exceeds {self.MAX_WRITE_BYTES}B limit",
                    detail=f"Content size {len(content)} exceeds limit {self.MAX_WRITE_BYTES}",
                )
        return HookResult(HookDecision.ALLOW)


class RateLimitHook(ToolHook):
    """Rate-limits tool calls per tool name within a time window."""

    def __init__(self, max_calls: int = 20, window_sec: float = 60.0):
        self.max_calls = max_calls
        self.window_sec = window_sec
        self._history: dict[str, list[float]] = {}

    def before(self, tool_name: str, args: dict) -> HookResult:
        now = time.time()
        history = self._history.setdefault(tool_name, [])
        history[:] = [t for t in history if now - t < self.window_sec]
        if len(history) >= self.max_calls:
            return HookResult(
                HookDecision.DENY,
                reason=f"rate limit: {self.max_calls} calls/{self.window_sec}s",
                detail=f"Tool '{tool_name}' called {len(history)} times in {self.window_sec}s window",
            )
        history.append(now)
        return HookResult(HookDecision.ALLOW)


class PlanModeHook(ToolHook):
    """Blocks write/execute tools in plan mode. Enable by passing to Agent.

    Read-only tools allowed in plan mode: read_file, list_directory, web_search, web_fetch.
    All other tools (write_file, run_bash, task, etc.) are denied.
    """

    READ_ONLY = {"read_file", "list_directory", "web_search", "web_fetch"}

    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def before(self, tool_name: str, args: dict) -> HookResult:
        if not self.enabled:
            return HookResult(HookDecision.ALLOW)
        if tool_name in self.READ_ONLY:
            return HookResult(HookDecision.ALLOW)
        return HookResult(
            HookDecision.DENY,
            reason="plan mode: read-only",
            detail=f"Tool '{tool_name}' is blocked in plan mode. Only {sorted(self.READ_ONLY)} are allowed.",
        )


class AskModeHook(ToolHook):
    """Returns ASK for write/execute tools — pauses pending human approval.

    Use --mode ask. Read-only tools pass through.
    """

    READ_ONLY = PlanModeHook.READ_ONLY

    def __init__(self, enabled: bool = False, run_dir: str = ""):
        self.enabled = enabled
        self.run_dir = run_dir

    def set_run_dir(self, run_dir: str):
        self.run_dir = run_dir

    def before(self, tool_name: str, args: dict) -> HookResult:
        if not self.enabled:
            return HookResult(HookDecision.ALLOW)
        if tool_name in self.READ_ONLY:
            return HookResult(HookDecision.ALLOW)
        import secrets
        call_id = secrets.token_hex(8)
        return HookResult(
            HookDecision.ASK,
            reason=f"needs approval: {tool_name}",
            detail=f"Tool '{tool_name}' requires human approval in ask mode",
            call_id=call_id,
        )
