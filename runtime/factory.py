"""运行时构建器 — Agent 构造。

提供两种构建方式：

1. 全自动构建（含默认工具链）：

    agent = build_runtime(mode="yolo")

2. 分段构建（自定义 tools / hooks / system_prompt）：

    tools = [read_file, write_file, my_custom_tool]
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    agent = build_agent(llm=my_llm, tools=tools, hooks=hooks, system_prompt="...")
"""
from __future__ import annotations

from runtime.core.agent import Engine
from runtime.core.llm import LLMProtocol, get_llm
from runtime.tools import default_tools, make_skill_tool, make_task_tool
from runtime.context import ContextManager, build_system_prompt
from runtime.settings import Settings, settings as _default_settings
from runtime.skills import discover_skills
from runtime.toolkit import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook


def _build_hooks(mode: str = "yolo") -> HookPipeline:
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    if mode == "plan":
        hooks.register(PlanModeHook(enabled=True))
    elif mode == "ask":
        hooks.register(AskModeHook(enabled=True))
    hooks.register(RateLimitHook(max_calls=30, window_sec=60.0))
    return hooks


def build_agent(
    llm: LLMProtocol,
    tools: list,
    hooks: HookPipeline | None = None,
    context_manager: ContextManager | None = None,
    system_prompt: str | None = None,
    settings: Settings | None = None,
) -> Engine:
    """分段构建：用显式提供的组件构造 Agent，不附加任何默认工具/技能。"""
    cfg: Settings = settings or _default_settings
    hooks = hooks or HookPipeline()
    cm: ContextManager = context_manager or ContextManager()
    sp: str = system_prompt or build_system_prompt(cfg.agents_path, cfg.skills_dir)
    return Engine(llm=llm, tools=tools, hooks=hooks, context=cm, system_prompt=sp)


def build_runtime(
    llm_override: LLMProtocol | None = None,
    tools_override: list | None = None,
    mode: str = "yolo",
    settings: Settings | None = None,
) -> Engine:
    """全自动构建：用默认工具链 + 可选自定义工具构造 Agent。

    若不传 ``tools_override``，使用 ``default_tools()``（含 MCP 发现）。
    若传了 ``tools_override``，**替换**全部默认工具（不合并）。
    """
    cfg: Settings = settings or _default_settings
    tools: list = tools_override if tools_override is not None else default_tools()
    hooks: HookPipeline = _build_hooks(mode)
    llm: LLMProtocol = llm_override or get_llm(cfg)
    if tools_override is None:
        skills = discover_skills(cfg.skills_dir)
        if skills:
            tools.append(make_skill_tool(skills))
        tools.append(make_task_tool(llm, tools, hooks=hooks, context_manager=ContextManager()))
    return Engine(
        llm=llm, tools=tools, context=ContextManager(), hooks=hooks,
        system_prompt=build_system_prompt(cfg.agents_path, cfg.skills_dir),
    )
