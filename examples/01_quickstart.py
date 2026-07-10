#!/usr/bin/env python3
"""Quickstart: Build and run your first Agent Harness Runtime."""

import asyncio
from harness.llm import get_llm
from harness.core.agent import AgentRuntime
from harness.tools.builtin.file_ops import read_file, write_file, list_directory
from harness.tools.builtin.code_exec import run_python
from harness.tools.registry import ToolRegistry


async def main():
    registry = ToolRegistry()
    registry.register_all([read_file, write_file, list_directory, run_python])

    llm = get_llm()
    runtime = AgentRuntime(tools=registry.list_tools(), llm=llm)

    result = await runtime.ainvoke(
        "Write a file called hello.txt with content 'Hello from Agent Harness Runtime!'"
    )
    print(f"Steps: {result['step_count']}")
    print(f"Tokens: {result['total_tokens']}")
    print(f"Final: {result['messages'][-1].content[:200]}")

    result2 = await runtime.ainvoke("Read the file hello.txt")
    print(f"\nSteps: {result2['step_count']}")
    print(f"Content: {result2['messages'][-1].content[:200]}")


if __name__ == "__main__":
    asyncio.run(main())
