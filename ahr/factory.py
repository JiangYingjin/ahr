"""运行时构建器 — Agent 构造。"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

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
from runtime.tools.mcp_client import MCPClientManager
from ahr.config import resolve_agents_paths, resolve_skills_dirs


CACHE_DIR = Path(os.environ.get("AHR_CACHE_DIR", str(Path.home() / ".cache" / "ahr")))


# ── 工具过滤 ──────────────────────────────────────────────


def _filter_tools(tools: list) -> list:
    disabled = []
    config_path = Path.home() / ".config" / "ahr" / "config.json"
    if config_path.exists():
        try:
            disabled = json.loads(config_path.read_text()).get("disabled_tools", [])
        except (json.JSONDecodeError, OSError):
            pass
    env_disabled = os.environ.get("AHR_DISABLE_TOOLS", "").split(",")
    disabled.extend(d.strip() for d in env_disabled if d.strip())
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


def _discover_mcp_tools(cfg_path: Optional[str] = None) -> list:
    path = cfg_path or (
        os.environ.get("MCP_CONFIG_PATH")
        or next((p for p in [str(Path.home() / ".config" / "ahr" / "mcp.json"), "mcp-config.json"] if Path(p).exists()), None)
    )
    if not path or not Path(path).exists():
        return []

    try:
        cfg = json.loads(open(path).read())
        servers = cfg.get("mcp", cfg)
        if not servers:
            return []
    except (json.JSONDecodeError, OSError):
        return []

    mcp = MCPClientManager()
    for name, opts in servers.items():
        if opts.get("type") == "stdio":
            mcp.add_server(name, transport="stdio", command=opts["command"], args=opts.get("args", []))
        else:
            mcp.add_server(name, transport="http", url=opts.get("url", ""), api_key=opts.get("api_key", ""))
    try:
        schemas = asyncio.run(asyncio.wait_for(mcp._init_async(), timeout=15))
    except Exception:
        return []

    tools = []
    for s in schemas:
        def _make_fn(mc, mcp_name):
            def _call(**kwargs):
                return asyncio.run(mc.call_tool(mcp_name, kwargs))
            _call.__name__ = mcp_name
            return _call
        fn = _make_fn(mcp, s.name)
        fn.__doc__ = s.description or s.name
        tools.append(tool_from_info({
            "name": s.name,
            "description": s.description or s.name,
            "args_schema": s.input_schema if isinstance(s.input_schema, dict) else {"type": "object", "properties": {}},
            "func": fn,
        }))
    return tools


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


def _build_agent(mode: str, llm_override=None) -> Agent:
    tools = _filter_tools([read_file, write_file, list_directory, edit_file, run_bash, web_search, web_fetch])
    tools.extend(_discover_mcp_tools())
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
