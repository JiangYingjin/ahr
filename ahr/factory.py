"""运行时构建器 — 带缓存和延迟导入的 Agent 构造。"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

from harness.core.agent import Agent
from harness.core.llm import get_llm
from harness.core.subagent import SubagentRuntime, make_task_tool
from harness.core.types import tool, tool_from_info
from harness.context import ContextManager
from harness.toolkit import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook
from harness.tools.builtin.file_ops import read_file, write_file, list_directory
from harness.tools.builtin.code_exec import run_bash
from harness.tools.mcp_client import MCPClientManager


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
        mcp_tools = {s.name: s for s in schemas}
    except Exception:
        return []

    discovered = []

    if "web_search_exa" in mcp_tools:
        @tool(name="web_search", description="Search the web. Tries MCP first, then Exa API, then DuckDuckGo.")
        def web_search(query: str, num_results: int = 8) -> str:
            try:
                loop = asyncio.get_running_loop()
                return asyncio.run_coroutine_threadsafe(
                    mcp.call_tool("web_search_exa", {"query": query, "numResults": num_results}), loop).result(timeout=35)
            except Exception:
                from harness.tools.builtin.web_search import _exa_api_search, _ddg_search
                return _exa_api_search(query, num_results) or _ddg_search(query)
        discovered.append(web_search)

    if "web_fetch_exa" in mcp_tools:
        @tool(name="web_fetch", description="Read a webpage's full content. Tries MCP first, then direct HTTP fetch.")
        def web_fetch(url: str, max_chars: int = 10000) -> str:
            try:
                loop = asyncio.get_running_loop()
                return asyncio.run_coroutine_threadsafe(
                    mcp.call_tool("web_fetch_exa", {"urls": [url], "maxCharacters": max_chars}), loop).result(timeout=35)
            except Exception:
                import httpx
                try:
                    resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
                    return re.sub(r'<[^>]+>', ' ', resp.text)[:8000] if resp.status_code == 200 else f"Failed: HTTP {resp.status_code}"
                except Exception as e:
                    return f"Failed: {e}"
        discovered.append(web_fetch)

    return discovered


# ── Agent 构建 ────────────────────────────────────────────


def _build_agent(mode: str, llm_override=None) -> Agent:
    tools = _filter_tools([read_file, write_file, list_directory, run_bash])
    tools.extend(_discover_mcp_tools())
    hooks = _build_hooks(mode)
    llm = llm_override or get_llm()
    sub_llm = llm_override or get_llm()
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=ContextManager(), hooks=hooks)
    tools.append(make_task_tool(sub_runtime))
    return Agent(tools=tools, llm=llm, context_manager=ContextManager(), subagent_runtime=sub_runtime, hooks=hooks)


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
