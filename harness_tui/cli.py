#!/usr/bin/env python3
"""CLI entry point for Agent Harness Runtime.

Usage:
  agent-harness chat          # Interactive TUI (fast startup)
  agent-harness run <task>    # One-shot execution
"""

import json
import os
import sys
import argparse
import hashlib
import functools
from pathlib import Path

# 禁用 langsmith 自动追踪（省 ~160ms 冷 import）
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

CACHE_DIR = Path("/tmp/agent-harness-cache")


def _modules_warmed() -> bool:
    """Check if all heavy imports are already in sys.modules."""
    required = {"httpx", "harness"}
    return all(m in sys.modules for m in required)


@functools.lru_cache(maxsize=1)
def _build_runtime_once(env_key: str = ""):
    """Build runtime (cached per process). The env_key forces cache invalidation."""
    from harness.llm import get_llm
    from harness.core.agent import Agent
    from harness.core.types import tool_from_info
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_python
    from harness.tools.builtin.web_search import _exa_api_search, _ddg_search
    from harness.context.manager import ContextManager
    from harness.subagent import SubagentRuntime, make_task_tool
    from harness.tools.mcp_client import MCPClientManager

    tools = [read_file, write_file, list_directory, run_python]

    # MCP: read config from JSON file (Kilo-compatible format), auto-register tools
    _mcp_config_path = (
        os.environ.get("MCP_CONFIG_PATH")
        or next((p for p in [os.path.expanduser("~/.config/agent-harness/mcp.json"), "mcp-config.json"] if os.path.exists(p)), None)
    )
    if os.path.exists(_mcp_config_path):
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
                # Register discovered MCP tools with Exa API fallback for search
                _mcp_tools = {s.name: s for s in _schemas}
                if "web_search_exa" in _mcp_tools:
                    from harness.core.types import tool
                    @tool(name="web_search", description="Search the web for current information. Tries MCP first, then Exa API, then DuckDuckGo.")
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
                pass  # MCP unavailable → tools fall back to API/direct

    llm = get_llm()
    ctx = ContextManager()

    sub_llm = get_llm()
    sub_ctx = ContextManager()
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=sub_ctx)
    tools.append(make_task_tool(sub_runtime))

    return Agent(
        tools=tools,
        llm=llm,
        context_manager=ctx,
        subagent_runtime=sub_runtime,
    )


def _env_key() -> str:
    """Generate a cache key from .env content hash."""
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        return hashlib.md5(env_path.read_bytes()).hexdigest()[:12]
    return "default"


def build_runtime():
    """Build or retrieve cached Agent."""
    if _modules_warmed():
        return _build_runtime_once(_env_key())
    return _build_runtime_once(_env_key())


def cmd_run(task: str):
    import asyncio
    runtime = build_runtime()

    print(f"─── TASK ───────────────────────────────────────────────")
    print(f"  {task}")
    print(f"────────────────────────────────────────────────────────\n")

    async def _run():
        stream_started = False
        agent = None
        step_count = 0
        total_tokens = 0

        async for event_type, data in runtime.astream_events(task, recursion_limit=30, thread_id="cli_run"):
            if event_type == "token":
                token, full = data
                if not stream_started:
                    print("  ", end="", flush=True)
                    stream_started = True
                print(token, end="", flush=True)

            elif event_type == "reasoning":
                print(f"\n  ── reasoning ──\n  {data}", flush=True)

            elif event_type == "tool_start":
                tool_name, tool_args = data
                print(f"\n\n  🔧 {tool_name}({tool_args})", flush=True)

            elif event_type == "tool_result":
                tool_name, content = data
                print(f"\n  ✓ → {content[:200]}", flush=True)

            elif event_type == "sub_tool_call":
                tool_name, tool_args = data
                print(f"\n    ⤷ {tool_name}({tool_args})", flush=True)

            elif event_type == "sub_tool_result":
                tool_name, content = data
                print(f"\n    ✓ → {content[:200]}", flush=True)

            elif event_type == "sub_done":
                result = data
                total_tokens += result.total_tokens
                print(f"\n  ⚙ sub-agent done: {result.step_count:,} steps, {result.total_tokens:,} tok", flush=True)

            elif event_type == "sub_error":
                print(f"\n  ⚙ sub-agent error: {data}", flush=True)

            elif event_type == "agent_done":
                text, state = data
                if not stream_started and text.strip():
                    print(f"  {text}", flush=True)
                step_count = state.get("step_count", 0) or step_count
                total_tokens = state.get("total_tokens", 0) or total_tokens

            elif event_type == "error":
                print(f"\n  ✗ Error: {data}", flush=True)

        print(f"\n\n─── DONE ──────────────────────────────────────────────")
        print(f"  steps: {step_count:,}  |  tokens: {total_tokens:,}")
        print(f"────────────────────────────────────────────────────────")

    asyncio.run(_run())


def cmd_chat():
    from harness_tui.app import HarnessTUI
    app = HarnessTUI()
    app.run()


def main():
    parser = argparse.ArgumentParser(description="Agent Harness Runtime")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("chat", help="Interactive TUI chat")
    run_p = sub.add_parser("run", help="One-shot task execution")
    run_p.add_argument("task", help="Task description")

    args = parser.parse_args()
    if args.command == "chat":
        cmd_chat()
    elif args.command == "run":
        cmd_run(args.task)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
