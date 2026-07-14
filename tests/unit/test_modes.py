"""Pipeline composition: Plan/Yolo/Ask modes — each mode behavior tested exactly once."""

from harness.toolkit import HookDecision, HookPipeline, PlanModeHook, DenyListHook, RateLimitHook


class TestPlanModePipeline:
    """3 tests: read allow, write deny, yolo all. Priority is HookPipeline behavior."""

    def test_plan_mode_read_allowed_write_denied(self):
        p = HookPipeline(); p.register(PlanModeHook(enabled=True))
        assert p.run_before("read_file", {}).decision == HookDecision.ALLOW
        assert p.run_before("write_file", {}).decision == HookDecision.DENY
        assert p.run_before("run_bash", {}).decision == HookDecision.DENY

    def test_yolo_mode_all_allowed(self):
        p = HookPipeline(); p.register(PlanModeHook(enabled=False))
        assert p.run_before("write_file", {}).decision == HookDecision.ALLOW
        assert p.run_before("run_bash", {}).decision == HookDecision.ALLOW

    def test_deny_list_takes_priority(self):
        p = HookPipeline()
        p.register(DenyListHook()); p.register(PlanModeHook(enabled=True))
        assert p.run_before("run_bash", {"command": "rm -rf /"}).decision == HookDecision.DENY
