"""运行时构建器 — Agent 构造。"""

from __future__ import annotations

from typing import Any

from runtime.core.agent import Agent
from runtime.core.llm import get_llm
from runtime.tools.builtin.task import make_task_tool
from runtime.tools.builtin.skill import make_skill_tool
from runtime.context import ContextManager, build_agent_instructions
from runtime.settings import settings
from runtime.skills import discover_skills, format_available_skills
from runtime.toolkit import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook
from runtime.tools import read_file, write_file, list_directory, edit_file, run_bash, web_search, web_fetch
from runtime.tools.mcp import MCPClientManager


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


# ── System Prompt 构建 ──────────────────────────────────


def _build_system_prompt() -> str:
    parts: list[str] = []
    agents_path = settings.agents_path
    if agents_path.exists():
        parts.append(build_agent_instructions([agents_path]))
    skills_dir = settings.skills_dir
    if skills_dir.is_dir():
        skills = discover_skills([skills_dir])
        if skills:
            parts.append(
                "Skills provide specialized instructions for specific tasks. "
                "Use the load_skill tool to load a skill when a task matches its description."
            )
            parts.append(format_available_skills(skills))
    if not parts:
        parts.append("You are a helpful AI agent with access to tools.")
    return "\n\n".join(parts)


# ── Agent 构建 ────────────────────────────────────────────


def _build_tool_list() -> list:
    tools: list[Any] = [
        read_file, write_file, list_directory, edit_file,
        run_bash,  # web_search, web_fetch — 临时注释以测试 MCP Exa 工具
    ]
    tools.extend(MCPClientManager.discover())
    return tools


def build_runtime(llm_override=None, mode: str = "yolo") -> Agent:
    """构建 Agent 运行时。mode: yolo | plan | ask。"""
    tools = _build_tool_list()
    hooks = _build_hooks(mode)
    llm = llm_override or get_llm()
    skills_dir = settings.skills_dir
    if skills_dir.is_dir():
        skills = discover_skills([skills_dir])
        if skills:
            tools.append(make_skill_tool(skills))
    tools.append(make_task_tool(llm, tools, hooks=hooks, context_manager=ContextManager()))
    return Agent(
        llm=llm, tools=tools, context=ContextManager(), hooks=hooks,
        system_prompt=_build_system_prompt(),
    )
