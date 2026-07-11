"""Runtime builder — cached Agent construction with lazy imports."""

import functools
import hashlib
import json
import os
import sys
from pathlib import Path


CACHE_DIR = Path("/tmp/agent-harness-cache")


def _modules_warmed() -> bool:
    required = {"httpx", "harness"}
    return all(m in sys.modules for m in required)


@functools.lru_cache(maxsize=1)
def _build_runtime_once(env_key: str = ""):
    from harness.llm import get_llm
    from harness.core.agent import Agent
    from harness.core.types import tool_from_info
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_python, run_bash
    from harness.tools.builtin.web_search import _exa_api_search, _ddg_search
    from harness.context.manager import ContextManager
    from harness.subagent import SubagentRuntime, make_task_tool
    from harness.tools.mcp_client import MCPClientManager

    tools = [read_file, write_file, list_directory, run_python, run_bash]

    # Tool hooks — DenyList, SizeLimit, RateLimit
    from harness.tools.hooks import HookPipeline, DenyListHook, SizeLimitHook, RateLimitHook
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    hooks.register(RateLimitHook(max_calls=30, window_sec=60.0))

    _mcp_config_path = (
        os.environ.get("MCP_CONFIG_PATH")
        or next((p for p in [os.path.expanduser("~/.config/agent-harness/mcp.json"), "mcp-config.json"] if os.path.exists(p)), None)
    )
    if _mcp_config_path and os.path.exists(_mcp_config_path):
        _mcp_cfg = json.loads(open(_mcp_config_path).read())
        _mcp_servers = _mcp_cfg.get("mcp", _mcp_cfg)
        if _mcp_servers:
            _mcp = MCPClientManager()
            for _name, _opts in _mcp_servers.items():
                if _opts.get("type") == "stdio":
                    _mcp.add_server(_name, transport="stdio", command=_opts["command"], args=_opts.get("args", []))
                else:
                    _mcp.add_server(_name, transport="http", url=_opts.get("url", ""), api_key=_opts.get("api_key", ""))
            import asyncio
            try:
                _schemas = asyncio.run(asyncio.wait_for(_mcp._init_async(), timeout=15))
                _mcp_tools = {s.name: s for s in _schemas}
                if "web_search_exa" in _mcp_tools:
                    from harness.core.types import tool
                    @tool(name="web_search", description="Search the web. Tries MCP first, then Exa API, then DuckDuckGo.")
                    def web_search(query: str, num_results: int = 8) -> str:
                        import asyncio
                        try:
                            loop = asyncio.get_running_loop()
                            r = asyncio.run_coroutine_threadsafe(_mcp.call_tool("web_search_exa", {"query": query, "numResults": num_results}), loop).result(timeout=35)
                        except Exception:
                            r = _exa_api_search(query, num_results) or _ddg_search(query)
                        return r
                    tools.append(web_search)
                if "web_fetch_exa" in _mcp_tools:
                    from harness.core.types import tool
                    @tool(name="web_fetch", description="Read a webpage's full content. Tries MCP first, then direct HTTP fetch.")
                    def web_fetch(url: str, max_chars: int = 10000) -> str:
                        import asyncio
                        try:
                            loop = asyncio.get_running_loop()
                            r = asyncio.run_coroutine_threadsafe(_mcp.call_tool("web_fetch_exa", {"urls": [url], "maxCharacters": max_chars}), loop).result(timeout=35)
                        except Exception:
                            import httpx, re
                            try:
                                resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
                                text = re.sub(r'<[^>]+>', ' ', resp.text) if resp.status_code == 200 else f"Failed: HTTP {resp.status_code}"
                            except Exception as e:
                                text = f"Failed: {e}"
                            r = text[:8000]
                        return r
                    tools.append(web_fetch)
            except Exception:
                pass

    llm = get_llm()
    ctx = ContextManager()

    sub_llm = get_llm()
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


def build_replay_runtime(jsonl_path: str):
    """Build Agent with MockChatModel for deterministic replay."""
    from ahr.events.checkpoint import MockChatModel
    from harness.core.agent import Agent
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_python, run_bash
    from harness.context.manager import ContextManager
    from harness.subagent import SubagentRuntime, make_task_tool
    from harness.tools.hooks import HookPipeline, DenyListHook, RateLimitHook

    tools = [read_file, write_file, list_directory, run_python, run_bash]
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    hooks.register(RateLimitHook(max_calls=30, window_sec=60.0))

    llm = MockChatModel.from_jsonl(jsonl_path)
    ctx = ContextManager()

    sub_llm = MockChatModel.from_jsonl(jsonl_path)
    sub_ctx = ContextManager()
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=sub_ctx, hooks=hooks)
    tools.append(make_task_tool(sub_runtime))

    print(f"  [replay] {llm.replay_count} LLM responses loaded")
    return Agent(tools=tools, llm=llm, context_manager=ctx, subagent_runtime=sub_runtime, hooks=hooks)


def _env_key() -> str:
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        return hashlib.md5(env_path.read_bytes()).hexdigest()[:12]
    return "default"


def build_runtime():
    if _modules_warmed():
        return _build_runtime_once(_env_key())
    return _build_runtime_once(_env_key())
