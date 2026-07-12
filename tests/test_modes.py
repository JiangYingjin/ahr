"""Tests for execution modes — PlanModeHook, pipeline integration."""

from harness.tools.hooks import (
    HookDecision, HookPipeline, HookResult,
    PlanModeHook, DenyListHook, RateLimitHook,
)


class TestPlanModeHook:
    def test_read_only_tools_allowed(self):
        hook = PlanModeHook(enabled=True)
        for tool in ["read_file", "list_directory", "web_search", "web_fetch"]:
            r = hook.before(tool, {})
            assert r.decision == HookDecision.ALLOW, f"{tool} should be allowed"

    def test_write_tools_denied(self):
        hook = PlanModeHook(enabled=True)
        for tool in ["write_file", "run_bash", "task", "run_python"]:
            r = hook.before(tool, {})
            assert r.decision == HookDecision.DENY, f"{tool} should be denied"
            assert "plan mode" in r.reason

    def test_disabled_allows_all(self):
        hook = PlanModeHook(enabled=False)
        for tool in ["write_file", "run_bash", "read_file", "web_search"]:
            r = hook.before(tool, {})
            assert r.decision == HookDecision.ALLOW


class TestPlanModePipeline:
    def test_pipeline_with_plan_mode(self):
        pipeline = HookPipeline()
        pipeline.register(PlanModeHook(enabled=True))

        assert pipeline.run_before("read_file", {}).decision == HookDecision.ALLOW
        assert pipeline.run_before("write_file", {}).decision == HookDecision.DENY
        assert pipeline.run_before("run_bash", {}).decision == HookDecision.DENY

    def test_pipeline_with_yolo_mode(self):
        pipeline = HookPipeline()
        pipeline.register(PlanModeHook(enabled=False))

        assert pipeline.run_before("write_file", {}).decision == HookDecision.ALLOW
        assert pipeline.run_before("run_bash", {}).decision == HookDecision.ALLOW

    def test_pipeline_deny_list_takes_priority(self):
        pipeline = HookPipeline()
        pipeline.register(DenyListHook())
        pipeline.register(PlanModeHook(enabled=True))

        # DenyList should block dangerous commands even in plan mode
        r = pipeline.run_before("run_bash", {"command": "rm -rf /"})
        assert r.decision == HookDecision.DENY
        assert "DenyList" in r.reason or "rm" in r.reason

    def test_rate_limit_still_works(self):
        pipeline = HookPipeline()
        pipeline.register(PlanModeHook(enabled=True))
        pipeline.register(RateLimitHook(max_calls=2, window_sec=60))

        assert pipeline.run_before("read_file", {}).decision == HookDecision.ALLOW
        assert pipeline.run_before("read_file", {}).decision == HookDecision.ALLOW
        r = pipeline.run_before("read_file", {})
        assert r.decision == HookDecision.DENY
        assert "rate limit" in r.reason
