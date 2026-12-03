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

from typing import Any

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


def _experience_text(cfg: Settings) -> str:
    """读取经验库摘要（仅当配置显式开启）。"""
    if cfg.experience_inject != "on":
        return ""
    from runtime.evolve.store import summarize_for_prompt
    return summarize_for_prompt(cfg.experience_domain)


def _memory_text(cfg: Settings) -> str:
    """读取记忆摘要（off / abstract / overview）。"""
    if cfg.memory_inject == "off":
        return ""
    from runtime.memory.store import memory_prompt
    return memory_prompt(cfg.memory_domain, mode=cfg.memory_inject)


def _evolved_text(cfg: Settings) -> str:
    """已采用 harness 改动的注入文本（AHR_EVOLVE_APPLY=off 可关闭）。"""
    if cfg.evolve_apply != "on":
        return ""
    from runtime.evolve.apply import overlay_prompt
    domain = None if cfg.evolve_domain in ("", "all") else cfg.evolve_domain
    return overlay_prompt(domain=domain, base=cfg.ahr_dir / "evolve")


def _attach_evolved_budget(engine: Engine, cfg: Settings) -> None:
    """把已采用的 max_steps 改动挂到 runtime 上，由 run_session 解析。"""
    if cfg.evolve_apply != "on":
        return
    from runtime.evolve.apply import overlay_max_steps
    domain = None if cfg.evolve_domain in ("", "all") else cfg.evolve_domain
    engine.max_steps_hint = overlay_max_steps(25, domain=domain, base=cfg.ahr_dir / "evolve")


def build_agent(
    llm: LLMProtocol,
    tools: list,
    hooks: HookPipeline | None = None,
    context_manager: ContextManager | None = None,
    system_prompt: str | None = None,
    settings: Settings | None = None,
    policy: Any | None = None,
) -> Engine:
    """分段构建：用显式提供的组件构造 Agent，不附加任何默认工具/技能。"""
    cfg: Settings = settings or _default_settings
    hooks = hooks or HookPipeline()
    cm: ContextManager = context_manager or ContextManager()
    sp: str = system_prompt or build_system_prompt(
        cfg.agents_path, cfg.skills_dir,
        experience=_experience_text(cfg), memory=_memory_text(cfg),
        evolved=_evolved_text(cfg))
    engine = Engine(llm=llm, tools=tools, hooks=hooks, context=cm, system_prompt=sp, policy=policy)
    _attach_evolved_budget(engine, cfg)
    return engine


def build_runtime(
    llm_override: LLMProtocol | None = None,
    tools_override: list | None = None,
    mode: str = "yolo",
    settings: Settings | None = None,
    policy: Any | None = None,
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
    engine = Engine(
        llm=llm, tools=tools, context=ContextManager(), hooks=hooks,
        system_prompt=build_system_prompt(
            cfg.agents_path, cfg.skills_dir,
            experience=_experience_text(cfg), memory=_memory_text(cfg),
            evolved=_evolved_text(cfg)),
        policy=policy,
    )
    _attach_evolved_budget(engine, cfg)
    return engine
