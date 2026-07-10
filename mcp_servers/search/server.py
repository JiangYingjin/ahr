#!/usr/bin/env python3
"""MCP Search Server — exposes web search over MCP protocol."""

import httpx
from mcp.server import FastMCP

mcp = FastMCP("search-server")


@mcp.tool()
async def web_search(query: str) -> str:
    """Search the web for information. Use this for real-time or current queries."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://lite.duckduckgo.com/lite/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            return f"Search results for '{query}' ({len(resp.text)} chars)"
    except Exception as e:
        return f"Search error: {e}"


@mcp.tool()
async def get_current_time() -> str:
    """Get the current date and time."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    mcp.run(transport="stdio")
