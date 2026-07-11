#!/usr/bin/env python3
"""CLI entry point for Agent Harness Runtime.

Usage:
  agent-harness chat          # Interactive TUI (fast startup)
  agent-harness run <task>    # One-shot execution
"""

import os
import sys
import argparse

# 禁用 langsmith 自动追踪（省 ~160ms 冷 import）
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")


def build_runtime():
    from harness.llm import get_llm
    from harness.core.agent import AgentRuntime
    from harness.tools.registry import ToolRegistry
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_python
    from harness.context.manager import ContextManager

    registry = ToolRegistry()
    registry.register_all([read_file, write_file, list_directory, run_python])
    llm = get_llm()
    ctx = ContextManager()
    return AgentRuntime(
        tools=registry.list_tools(),
        llm=llm,
        context_manager=ctx,
    )


def cmd_run(task: str):
    import asyncio
    runtime = build_runtime()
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
