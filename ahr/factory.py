"""运行时构建器 — Agent 构造。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from runtime.core.agent import Agent, AgentConfig
from runtime.core.llm import get_llm
from runtime.tools.builtin.task import make_task_tool
from runtime.tools.builtin.skill import make_skill_tool
from runtime.core.types import tool_from_info
from runtime.context import ContextManager, build_agent_instructions
from runtime.skills import discover_skills, format_available_skills
from runtime.toolkit import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook
from runtime.tools.builtin.file_ops import read_file, write_file, list_directory, edit_file
from runtime.tools.builtin.code_exec import run_bash
from runtime.tools.builtin.web_search import web_search, web_fetch
from runtime.tools.mcp_client import (
    MCPClientManager,
    resolve_mcp_config,
    register_servers,
    ToolCallable,
)
from ahr.config import resolve_agents_paths, resolve_skills_dirs

CACHE_DIR = Path(os.environ.get("AHR_CACHE_DIR", str(Path.home() / ".cache" / "ahr")))


# ── 工具过滤 ──────────────────────────────────────────────


def _load_disabled_tool_names() -> set[str]:
    disabled: set[str] = set()
    config_path = Path.home() / ".config" / "ahr" / "config.json"
    if config_path.exists():
        try:
            items = json.loads(config_path.read_text()).get("disabled_tools", [])
            disabled.update(items)
        except Exception:
            pass
    env = os.environ.get("AHR_DISABLE_TOOLS", "")
    if env:
        disabled.update(t.strip() for t in env.split(",") if t.strip())
    return disabled


def _filter_tools(tools: list) -> list:
    disabled = _load_disabled_tool_names()
    return [t for t in tools if t.name not in disabled] if disabled else tools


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


# ── MCP 工具发现 ──────────────────────────────────────────


def _discover_mcp_tools() -> list:
    servers = resolve_mcp_config()
    if not servers:
        return []

    mcp = MCPClientManager()
    register_servers(mcp, servers)

    # 从磁盘缓存加载（不阻塞启动）
    schemas = mcp.get_cached_tools()

    # 后台异步连接 + 发现 + 更新缓存
    mcp.background_sync()

    return [_wrap_mcp_tool(mcp, s) for s in schemas]


def _wrap_mcp_tool(mcp: MCPClientManager, schema: Any) -> Any:
    callable_obj = ToolCallable(mcp, schema.name, schema.description or schema.name)
    return tool_from_info({
        "name": schema.name,
        "description": schema.description or schema.name,
        "args_schema": (
            schema.input_schema
            if isinstance(schema.input_schema, dict)
            else {"type": "object", "properties": {}}
        ),
        "func": callable_obj,
    })


# ── System Prompt 构建 ──────────────────────────────────


def _build_system_prompt() -> str:
    parts: list[str] = []
    agents_paths: list[Path] = resolve_agents_paths()
    if agents_paths:
        parts.append(build_agent_instructions(agents_paths))
    skills: list[Any] = discover_skills(resolve_skills_dirs())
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


def _build_tool_list(mode: str) -> list:
    tools: list[Any] = [
        read_file, write_file, list_directory, edit_file,
        run_bash, web_search, web_fetch,
    ]
    tools.extend(_discover_mcp_tools())
    return _filter_tools(tools)


def _build_agent(mode: str, llm_override=None) -> Agent:
    tools = _build_tool_list(mode)
    hooks = _build_hooks(mode)
    llm = llm_override or get_llm()
    skills: list[Any] = discover_skills(resolve_skills_dirs())
    if skills:
        tools.append(make_skill_tool(skills))
    tools.append(make_task_tool(llm, tools, hooks=hooks, context_manager=ContextManager()))
    return Agent(AgentConfig(
        llm=llm, tools=tools, context=ContextManager(), hooks=hooks,
        system_prompt=_build_system_prompt(),
    ))


def build_runtime(llm_override=None, mode: str = "yolo") -> Agent:
    """构建 Agent 运行时。mode: yolo | plan | ask。"""
    return _build_agent(mode, llm_override=llm_override)
