"""Runtime builder — unified Agent construction with shared component setup."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from harness.core.agent import Agent
from harness.core.types import tool_from_info
from harness.tools.builtin.file_ops import read_file, write_file, list_directory
from harness.tools.builtin.code_exec import run_bash
from harness.context.manager import ContextManager
from harness.core.subagent import SubagentRuntime, make_task_tool
from harness.tools.hooks import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook
from harness.tools.mcp_client import MCPClientManager
from harness.core.llm import get_llm


def _filter_tools(tools: list) -> list:
    """根据配置文件或 AHR_DISABLE_TOOLS 环境变量过滤工具列表。"""
    import json, os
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


def _build_hooks(mode: str = "yolo") -> HookPipeline:
    """Standard hook pipeline for all run modes."""
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    if mode == "plan":
        hooks.register(PlanModeHook(enabled=True))
    elif mode == "ask":
        hooks.register(AskModeHook(enabled=True))
    hooks.register(RateLimitHook(max_calls=30, window_sec=60.0))
    return hooks


def _discover_mcp_tools(cfg_path: Optional[str] = None) -> list:
    """Discover MCP tools from config. Returns list of tool functions or empty list on failure."""
    import json, os, asyncio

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

    from harness.core.types import tool
    import httpx, re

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
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                r = asyncio.run_coroutine_threadsafe(
                    mcp.call_tool("web_search_exa", {"query": query, "numResults": num_results}),
                    loop,
                ).result(timeout=35)
            except Exception:
                from harness.tools.builtin.web_search import _exa_api_search, _ddg_search
                r = _exa_api_search(query, num_results) or _ddg_search(query)
            return r
        discovered.append(web_search)

    if "web_fetch_exa" in mcp_tools:
        @tool(name="web_fetch", description="Read a webpage's full content. Tries MCP first, then direct HTTP fetch.")
        def web_fetch(url: str, max_chars: int = 10000) -> str:
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                r = asyncio.run_coroutine_threadsafe(
                    mcp.call_tool("web_fetch_exa", {"urls": [url], "maxCharacters": max_chars}),
                    loop,
                ).result(timeout=35)
            except Exception:
                import httpx, re
                try:
                    resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
                    text = re.sub(r'<[^>]+>', ' ', resp.text) if resp.status_code == 200 else f"Failed: HTTP {resp.status_code}"
                except Exception as e:
                    text = f"Failed: {e}"
                r = text[:8000]
            return r
        discovered.append(web_fetch)

    return discovered


class RuntimeBuilder:
    """Unified Agent construction.

    Usage::
        builder = RuntimeBuilder(mode="yolo")
        agent = builder.build()

        builder = RuntimeBuilder(mode="yolo")
        agent = builder.build_for_replay(mock_llm)
    """

    def __init__(self, mode: str = "yolo", custom_llm=None):
        self.mode = mode
        self.custom_llm = custom_llm

    def build(self) -> Agent:
        """Build a full Agent for normal execution."""
        tools = _filter_tools([read_file, write_file, list_directory, run_bash])
        tools.extend(_discover_mcp_tools())

        hooks = _build_hooks(self.mode)
        llm = self.custom_llm or get_llm()
        ctx = ContextManager()

        sub_llm = self.custom_llm or get_llm()
        sub_ctx = ContextManager()
        sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=sub_ctx, hooks=hooks)
        tools.append(make_task_tool(sub_runtime))

        return Agent(
            tools=tools,
            llm=llm,
            context_manager=ctx,
            subagent_runtime=sub_runtime,
            hooks=hooks,
        )

    def build_for_replay(self, mock_llm) -> Agent:
        """Build Agent with a mock LLM (no MCP, no subagent hooks)."""
        tools = _filter_tools([read_file, write_file, list_directory, run_bash])
        # Skip MCP for replay — deterministic mock only
        hooks = _build_hooks(self.mode)
        ctx = ContextManager()
        sub_ctx = ContextManager()
        sub_runtime = SubagentRuntime(llm=mock_llm, tools=tools, context_manager=sub_ctx, hooks=hooks)
        tools.append(make_task_tool(sub_runtime))

        return Agent(
            tools=tools,
            llm=mock_llm,
            context_manager=ctx,
            subagent_runtime=sub_runtime,
            hooks=hooks,
        )


__all__ = ["RuntimeBuilder"]
