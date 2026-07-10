#!/usr/bin/env python3
"""MCP Filesystem Server — exposes file operations over MCP protocol."""

import os
from mcp.server import FastMCP

mcp = FastMCP("filesystem-server")
WORKSPACE = os.path.abspath(os.environ.get("AGENT_WORKSPACE", "/tmp/agent-workspace"))


def _safe_path(path: str) -> str:
    abs_path = os.path.abspath(os.path.join(WORKSPACE, path))
    if not abs_path.startswith(WORKSPACE):
        raise ValueError(f"Path traversal detected: {path}")
    return abs_path


@mcp.tool()
async def read_file(path: str) -> str:
    """Read the contents of a file from the allowed workspace directory."""
    safe = _safe_path(path)
    if not os.path.exists(safe):
        return f"Error: file not found: {path}"
    with open(safe) as f:
        return f.read()


@mcp.tool()
async def write_file(path: str, content: str) -> str:
    """Write content to a file in the allowed workspace directory."""
    safe = _safe_path(path)
    os.makedirs(os.path.dirname(safe), exist_ok=True)
    with open(safe, "w") as f:
        f.write(content)
    return f"Written {len(content)} bytes to {path}"


@mcp.tool()
async def list_directory(path: str = "/") -> list[str]:
    """List files and directories in a given path within the workspace."""
    safe = _safe_path(path)
    if not os.path.exists(safe):
        return [f"Error: directory not found: {path}"]
    return os.listdir(safe)


@mcp.tool()
async def get_workspace_info() -> str:
    """Get information about the workspace directory."""
    os.makedirs(WORKSPACE, exist_ok=True)
    files = os.listdir(WORKSPACE)
    return f"Workspace: {WORKSPACE}\nFiles: {len(files)}"


if __name__ == "__main__":
    os.makedirs(WORKSPACE, exist_ok=True)
    mcp.run(transport="stdio")
