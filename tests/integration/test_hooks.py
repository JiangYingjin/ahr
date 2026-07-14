"""Hook pipeline integration: chain-of-responsibility short-circuit behavior."""

from harness.toolkit import HookPipeline, DenyListHook, PlanModeHook, AskModeHook, HookDecision


class TestHookPipeline:
    def test_allows_by_default(self):
        assert HookPipeline().run_before("read_file", {}).decision == HookDecision.ALLOW

    def test_deny_shortcircuits(self):
        p = HookPipeline(); p.register(DenyListHook()); p.register(PlanModeHook(enabled=True))
        assert p.run_before("run_bash", {"command": "rm -rf /"}).decision == HookDecision.DENY

    def test_ask_shortcircuits(self):
        p = HookPipeline(); p.register(AskModeHook(enabled=True)); p.register(DenyListHook())
        assert p.run_before("write_file", {}).decision == HookDecision.ASK

    def test_composition_plan_mode(self):
        p = HookPipeline(); p.register(DenyListHook()); p.register(PlanModeHook(enabled=True))
        assert p.run_before("run_bash", {"command": "rm -rf /"}).decision == HookDecision.DENY
        assert p.run_before("write_file", {"path": "/tmp/x.txt"}).decision == HookDecision.DENY
