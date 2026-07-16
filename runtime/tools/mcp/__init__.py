"""MCP 模型上下文协议客户端 — stdio / HTTP 双传输，后台非阻塞初始化。

一行使用：::

    from runtime.tools.mcp import MCPClientManager
    mcp_tools = MCPClientManager.discover()
"""

from runtime.tools.mcp._models import MCPToolSchema, MCPServerInfo
from runtime.tools.mcp._config import resolve_mcp_config, register_servers
from runtime.tools.mcp._client import JsonRpcTransport, StdioMCPClient, HTTPMCPClient, ToolSchemaCache
from runtime.tools.mcp._manager import BackgroundLoop, MCPClientManager, ToolCallable

__all__ = [
    "MCPToolSchema", "MCPServerInfo",
    "resolve_mcp_config", "register_servers",
    "JsonRpcTransport", "StdioMCPClient", "HTTPMCPClient", "ToolSchemaCache",
    "BackgroundLoop", "MCPClientManager", "ToolCallable",
]
