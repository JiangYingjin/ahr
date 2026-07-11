#!/usr/bin/env python3
"""CLI entry point for Agent Harness Runtime.

Usage:
  agent-harness chat          # Interactive TUI (fast startup)
  agent-harness run <task>    # One-shot execution
"""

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
    required = {"langchain_core", "langgraph", "httpx", "harness"}
    return all(m in sys.modules for m in required)


@functools.lru_cache(maxsize=1)
def _build_runtime_once(env_key: str = ""):
    """Build runtime (cached per process). The env_key forces cache invalidation."""
    from harness.llm import get_llm
    from harness.core.agent import AgentRuntime
    from harness.tools.registry import ToolRegistry
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_python
    from harness.tools.builtin.web_search import web_search, web_fetch
    from harness.context.manager import ContextManager
    from harness.subagent import SubagentRuntime, make_task_tool

    registry = ToolRegistry()
    registry.register_all([read_file, write_file, list_directory, run_python, web_search, web_fetch])
    llm = get_llm()
    ctx = ContextManager()

    # Create sub-agent runtime (uses same LLM + tools minus task to prevent recursion)
    sub_llm = get_llm()
    sub_ctx = ContextManager()
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=[read_file, write_file, list_directory, run_python, web_search, web_fetch], context_manager=sub_ctx)
    registry.register(make_task_tool(sub_runtime))

    return AgentRuntime(
        tools=registry.list_tools(),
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
    """Build or retrieve cached AgentRuntime."""
    if _modules_warmed():
        return _build_runtime_once(_env_key())
    return _build_runtime_once(_env_key())


def cmd_run(task: str):
    import asyncio
    runtime = build_runtime(use_cache=True)
    result = asyncio.run(runtime.ainvoke(task))
    final = result["messages"][-1]
    content = final.content if hasattr(final, "content") else str(final)
    print(content)
    print(f"\n[steps: {result.get('step_count', 0)} | tokens: {result.get('total_tokens', 0)}]")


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
