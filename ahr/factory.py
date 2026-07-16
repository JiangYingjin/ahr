"""运行时构建器 — Agent 构造。"""

from __future__ import annotations

from runtime.core.agent import Agent
from runtime.core.llm import get_llm
from runtime.tools import default_tools, make_skill_tool, make_task_tool
from runtime.context import ContextManager, build_system_prompt
from runtime.settings import settings
from runtime.skills import discover_skills
from runtime.toolkit import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook


# ── 钩子管道 ──────────────────────────────────────────────


def _build_hooks(mode: str = "yolo") -> HookPipeline:
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    if mode == "plan":
        hooks.register(PlanModeHook(enabled=True))
    elif mode == "ask":
        hooks.register(AskModeHook(enabled=True))
    hooks.register(RateLimitHook(max_calls=30, window_sec=60.0))
    return hooks


# ── Agent 构建 ────────────────────────────────────────────


def build_runtime(llm_override=None, mode: str = "yolo") -> Agent:
    tools = default_tools()
    hooks = _build_hooks(mode)
    llm = llm_override or get_llm()
    skills = discover_skills(settings.skills_dir)
    if skills:
        tools.append(make_skill_tool(skills))
    tools.append(make_task_tool(llm, tools, hooks=hooks, context_manager=ContextManager()))
    return Agent(
        llm=llm, tools=tools, context=ContextManager(), hooks=hooks,
        system_prompt=build_system_prompt(settings.agents_path, settings.skills_dir),
    )
