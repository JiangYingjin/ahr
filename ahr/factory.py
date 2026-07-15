"""运行时构建器 — 带缓存和延迟导入的 Agent 构造。"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

from runtime.core.agent import Agent, AgentConfig
from runtime.core.llm import get_llm
from runtime.core.subagent import SubagentRuntime, make_task_tool
from runtime.core.types import tool_from_info
from runtime.context import ContextManager
from runtime.toolkit import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook
from runtime.tools.builtin.file_ops import read_file, write_file, list_directory, edit_file
from runtime.tools.builtin.code_exec import run_bash
from runtime.tools.builtin.web_search import web_search, web_fetch
from runtime.tools.mcp_client import MCPClientManager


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


# ── Agent 构建 ────────────────────────────────────────────


def _build_agent(mode: str, llm_override=None) -> Agent:
    tools = _filter_tools([read_file, write_file, list_directory, edit_file, run_bash, web_search, web_fetch])
    tools.extend(_discover_mcp_tools())
    hooks = _build_hooks(mode)
    llm = llm_override or get_llm()
    sub_llm = llm_override or get_llm()
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=ContextManager(), hooks=hooks)
    tools.append(make_task_tool(sub_runtime))
    return Agent(AgentConfig(llm=llm, tools=tools, context=ContextManager(), subagent_runtime=sub_runtime, hooks=hooks))


# ── 缓存层 ────────────────────────────────────────────────


def _env_key() -> str:
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        return hashlib.md5(env_path.read_bytes()).hexdigest()[:12]
    return "default"


@functools.lru_cache(maxsize=4)
def _build_runtime_once(env_key: str = "", mode: str = "yolo"):
    return _build_agent(mode)


def build_runtime(llm_override=None, mode: str = "yolo"):
    """构建 Agent 运行时。mode: yolo | plan | ask。

    若传 llm_override（如 MockChatModel），构建回放模式的 Agent；
    否则从缓存中取（按 .env 哈希 + mode 缓存）。"""
    if llm_override is not None:
        return _build_agent(mode, llm_override=llm_override)
    return _build_runtime_once(_env_key(), mode)
