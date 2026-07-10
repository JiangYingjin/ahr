#!/usr/bin/env python3
"""Example: Integrate MCP tools with the Agent Runtime."""

import asyncio
from harness.llm import get_llm
from harness.core.agent import AgentRuntime
from harness.tools.mcp_client import MCPClientManager
from harness.tools.registry import ToolRegistry


async def main():
    mcp = MCPClientManager()

    mcp.connect_stdio(
        "filesystem",
        "python3",
        ["mcp_servers/filesystem/server.py"],
    )

    mcp_tools = await mcp.get_all_tools()

    registry = ToolRegistry()
    registry.register_all(mcp_tools)

    print(f"Discovered {len(mcp_tools)} MCP tools:")
    for t in mcp_tools:
        print(f"  - {t.name}: {t.description[:60]}...")

    llm = get_llm()
    runtime = AgentRuntime(tools=registry.list_tools(), llm=llm)

    result = await runtime.ainvoke(
        "List the files in the workspace directory, then write a file called notes.txt"
    )
    print(f"\nSteps: {result['step_count']}")
    print(f"Tokens: {result['total_tokens']}")
    print(f"Result: {result['messages'][-1].content[:300]}")


if __name__ == "__main__":
    asyncio.run(main())
