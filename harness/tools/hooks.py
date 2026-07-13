"""工具钩子管道 — 安全、审计和限流的执行前钩子。

设计：
  每个钩子实现 `before(tool_name, args) → HookResult`。
  HookPipeline 按顺序运行所有已注册钩子。
  任何 DENY 结果都会短路并阻止执行。

灵感来自 Claude Code 的 PreToolUse 钩子系统 (learn-claude-code s04)。
"""

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class HookDecision(Enum):
    """钩子决策枚举：允许/拒绝/询问。"""
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass
class HookResult:
    """钩子执行结果。"""
    decision: HookDecision
    reason: str = ""
    detail: str = ""
    call_id: str = ""


class ToolHook:
    """工具执行钩子基类。重写 `before()`。"""

    def before(self, tool_name: str, args: dict) -> HookResult:
        """执行前检查，默认允许。"""
        return HookResult(HookDecision.ALLOW)

    @property
    def name(self) -> str:
        """返回钩子类名。"""
        return self.__class__.__name__


class HookPipeline:
    """编排 ToolHook 实例的链式调用。"""

    def __init__(self):
        self._hooks: list[ToolHook] = []
        self._audit: list[dict] = []

    def register(self, hook: ToolHook):
        """注册一个钩子到管道。"""
        self._hooks.append(hook)

    def run_before(self, tool_name: str, args: dict) -> HookResult:
        """依次运行所有已注册钩子，遇 DENY/ASK 则短路返回。"""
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
        """返回审计日志快照。"""
        return list(self._audit)


# ── 内置钩子 ──────────────────────────────────────────────


class DenyListHook(ToolHook):
    """阻止危险 shell 命令的执行。

    将工具名 + 命令文本与硬编码的拒绝列表匹配。
    类似于 Claude Code 的硬拒绝规则 (learn-claude-code s03)。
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
        """检查命令是否匹配拒绝列表。"""
        if tool_name not in ("run_bash", "run_python"):
            return HookResult(HookDecision.ALLOW)
        command = str(args.get("command", args.get("code", "")))
        for pattern, reason in self.DENY_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return HookResult(HookDecision.DENY, reason=reason, detail=f"DenyListHook matched: {reason}")
        return HookResult(HookDecision.ALLOW)


class SizeLimitHook(ToolHook):
    """限制文件写入操作的输出大小。"""

    MAX_WRITE_BYTES = 1_000_000  # 1MB

    def before(self, tool_name: str, args: dict) -> HookResult:
        """检查写入内容是否超过大小限制。"""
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
    """在时间窗口内按工具名限流。"""

    def __init__(self, max_calls: int = 20, window_sec: float = 60.0):
        self.max_calls = max_calls
        self.window_sec = window_sec
        self._history: dict[str, list[float]] = {}

    def before(self, tool_name: str, args: dict) -> HookResult:
        """检查是否超出速率限制。"""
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
    """在规划模式下阻止写入/执行工具。通过传递给 Agent 启用。

    规划模式下允许的只读工具：read_file, list_directory, web_search, web_fetch。
    所有其他工具（write_file, run_bash, task 等）均被拒绝。
    """

    READ_ONLY = {"read_file", "list_directory", "web_search", "web_fetch"}

    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def before(self, tool_name: str, args: dict) -> HookResult:
        """规划模式下只允许只读工具。"""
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
    """对写入/执行工具返回 ASK — 暂停等待人工审批。

    使用 --mode ask。只读工具允许通过。
    """

    READ_ONLY = PlanModeHook.READ_ONLY

    def __init__(self, enabled: bool = False, run_dir: str = ""):
        self.enabled = enabled
        self.run_dir = run_dir

    def set_run_dir(self, run_dir: str):
        """设置 ASK 模式的运行目录。"""
        self.run_dir = run_dir

    def before(self, tool_name: str, args: dict) -> HookResult:
        """对写/执行工具返回 ASK，等待人工审批。"""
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
