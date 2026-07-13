"""Hook pipeline tests — tool-level enforcement without LLM.

Tests the chain-of-responsibility hooks in isolation:
  - DenyListHook blocks dangerous shell commands via `before()`
  - RateLimitHook enforces per-window limits via `before()`
  - PlanModeHook allows read-only tools only via `before()`
  - AskModeHook asks for write tools via `before()`
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from harness.tools.hooks import (
    HookPipeline, DenyListHook, PlanModeHook, AskModeHook, RateLimitHook,
    HookDecision,
)


class TestDenyListHook:
    def test_allows_safe_tools(self):
        hook = DenyListHook()
        result = hook.before("read_file", {"path": "/tmp/x.txt"})
        assert result.decision == HookDecision.ALLOW

    def test_blocks_rm_root(self):
        hook = DenyListHook()
        result = hook.before("run_bash", {"command": "rm -rf /"})
        assert result.decision == HookDecision.DENY

    def test_blocks_shutdown(self):
        hook = DenyListHook()
        result = hook.before("run_bash", {"command": "shutdown -h now"})
        assert result.decision == HookDecision.DENY

    def test_allows_safe_command(self):
        hook = DenyListHook()
        result = hook.before("run_bash", {"command": "ls -la"})
        assert result.decision == HookDecision.ALLOW

    def test_python_not_blocked(self):
        """DenyListHook only checks run_bash/run_python commands."""
        hook = DenyListHook()
        result = hook.before("write_file", {"path": "/tmp/x.txt", "content": "rm -rf /"})
        assert result.decision == HookDecision.ALLOW


class TestRateLimitHook:
    def test_under_limit(self):
        hook = RateLimitHook(max_calls=10, window_sec=60.0)
        for _ in range(10):
            result = hook.before("read_file", {})
            assert result.decision == HookDecision.ALLOW

    def test_over_limit(self):
        hook = RateLimitHook(max_calls=3, window_sec=60.0)
        for _ in range(3):
            hook.before("read_file", {})
        exceeded = hook.before("read_file", {})
        assert exceeded.decision == HookDecision.DENY

    def test_over_limit_per_tool(self):
        """Rate limiting is per tool name."""
        hook = RateLimitHook(max_calls=2, window_sec=60.0)
        hook.before("read_file", {})
        hook.before("read_file", {})
        # Third read_file is blocked
        assert hook.before("read_file", {}).decision == HookDecision.DENY
        # write_file is still allowed (different tool)
        assert hook.before("write_file", {}).decision == HookDecision.ALLOW

    def test_resets_after_window(self):
        hook = RateLimitHook(max_calls=1, window_sec=0.01)
        hook.before("read_file", {})
        import time; time.sleep(0.02)
        result = hook.before("read_file", {})
        assert result.decision == HookDecision.ALLOW


class TestPlanModeHook:
    def test_blocks_write_file(self):
        hook = PlanModeHook(enabled=True)
        result = hook.before("write_file", {"path": "/tmp/x.txt"})
        assert result.decision == HookDecision.DENY
        assert "plan mode" in result.reason.lower()

    def test_blocks_run_bash(self):
        hook = PlanModeHook(enabled=True)
        result = hook.before("run_bash", {"command": "ls"})
        assert result.decision == HookDecision.DENY
        assert "plan mode" in result.reason.lower()

    def test_blocks_run_python(self):
        hook = PlanModeHook(enabled=True)
        result = hook.before("run_python", {"code": "print(1)"})
        assert result.decision == HookDecision.DENY

    def test_allows_read_tools(self):
        hook = PlanModeHook(enabled=True)
        for name in ["read_file", "list_directory"]:
            result = hook.before(name, {})
            assert result.decision == HookDecision.ALLOW, f"{name} should be ALLOW in plan mode"

    def test_disabled_allows_all(self):
        hook = PlanModeHook(enabled=False)
        result = hook.before("write_file", {"path": "/tmp/x.txt"})
        assert result.decision == HookDecision.ALLOW


class TestAskModeHook:
    def test_asks_for_write_file(self):
        hook = AskModeHook(enabled=True)
        result = hook.before("write_file", {"path": "/tmp/x.txt"})
        assert result.decision == HookDecision.ASK

    def test_asks_for_run_bash(self):
        hook = AskModeHook(enabled=True)
        result = hook.before("run_bash", {"command": "ls"})
        assert result.decision == HookDecision.ASK

    def test_no_ask_for_read_tools(self):
        hook = AskModeHook(enabled=True)
        for name in ["read_file", "list_directory"]:
            result = hook.before(name, {})
            assert result.decision == HookDecision.ALLOW, f"{name} should be ALLOW in ask mode"


class TestHookPipeline:
    """Chain-of-responsibility integration tests."""

    def test_pipeline_allows_by_default(self):
        pipe = HookPipeline()
        result = pipe.run_before("read_file", {})
        assert result.decision == HookDecision.ALLOW

    def test_pipeline_deny_shortcircuit(self):
        """First hook denies, rest are skipped."""
        pipe = HookPipeline()
        pipe.register(DenyListHook())
        pipe.register(PlanModeHook(enabled=True))  # plan mode would also allow read
        result = pipe.run_before("run_bash", {"command": "rm -rf /"})
        assert result.decision == HookDecision.DENY

    def test_pipeline_ask_shortcircuit(self):
        """ASK stops the pipeline just like DENY."""
        pipe = HookPipeline()
        pipe.register(AskModeHook(enabled=True))
        pipe.register(DenyListHook())
        result = pipe.run_before("write_file", {"path": "/tmp/x.txt"})
        assert result.decision == HookDecision.ASK

    def test_pipeline_composition_plan_mode(self):
        """In plan mode, DenyListHook runs first, then PlanModeHook."""
        pipe = HookPipeline()
        pipe.register(DenyListHook())
        pipe.register(PlanModeHook(enabled=True))
        # Dangerous command denied by DenyListHook before PlanModeHook
        result = pipe.run_before("run_bash", {"command": "rm -rf /"})
        assert result.decision == HookDecision.DENY
        # Safe write blocked by PlanModeHook
        result = pipe.run_before("write_file", {"path": "/tmp/x.txt"})
        assert result.decision == HookDecision.DENY
