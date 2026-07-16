"""MCP 管理器 — 编排多服务器连接、后台同步、工具注册。"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from runtime.tools.mcp._models import MCPToolSchema, MCPServerInfo
from runtime.tools.mcp._client import JsonRpcTransport, StdioMCPClient, HTTPMCPClient

log = logging.getLogger(__name__)


class BackgroundLoop:
    """模块级单例：一个常驻守护线程 + asyncio event loop。线程安全。"""

    _instance: BackgroundLoop | None = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    @classmethod
    def instance(cls) -> BackgroundLoop:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    def submit(self, coro: asyncio.Future[Any]) -> None:
        asyncio.run_coroutine_threadsafe(coro, self._loop)

    def __del__(self) -> None:
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)


class ToolCallable:
    """同步可调用，桥接异步工具调用。复用 BackgroundLoop。"""

    def __init__(self, manager: MCPClientManager, tool_name: str, description: str) -> None:
        self._manager: MCPClientManager = manager
        self._tool_name: str = tool_name
        self._description: str = description
        self.__name__: str = tool_name
        self.__doc__: str = description

    @property
    def name(self) -> str:
        return self._tool_name

    @property
    def description(self) -> str:
        return self._description

    def __call__(self, **kwargs: Any) -> str:
        return asyncio.run(self._manager.call_tool(self._tool_name, kwargs))


class MCPClientManager:
    """管理多个 MCP 服务器连接，提供统一的工具注册和调用。"""

    def __init__(self) -> None:
        self._clients: dict[str, JsonRpcTransport] = {}
        self._tool_to_server: dict[str, str] = {}

    def add_server(self, name: str, transport: str = "stdio", **kwargs: Any) -> None:
        if transport == "http":
            self._clients[name] = HTTPMCPClient(
                name=name, url=kwargs.get("url", ""),
                api_key=kwargs.get("api_key", ""))
        else:
            self._clients[name] = StdioMCPClient(
                MCPServerInfo(name=name, command=kwargs.get("command", ""),
                              args=kwargs.get("args", [])))

    def get_cached_tools(self) -> list[MCPToolSchema]:
        schemas: list[MCPToolSchema] = []
        for name, client in self._clients.items():
            cached = client.get_cached()
            if cached:
                for t in cached:
                    self._tool_to_server[t.name] = name
                schemas.extend(cached)
        return schemas

    def background_sync(self) -> None:
        bg = BackgroundLoop.instance()
        bg.submit(self._bg_sync())

    @classmethod
    def discover(cls) -> list:
        """从默认配置加载 MCP 工具（缓存优先，后台同步）。一行完成。"""
        from runtime.tools.mcp._config import resolve_mcp_config, register_servers
        servers = resolve_mcp_config()
        if not servers:
            return []
        self = cls()
        register_servers(self, servers)
        tools = self.build_tools()
        self.background_sync()
        return tools

    async def _bg_sync(self) -> None:
        try:
            await self._connect_all()
            await self._discover_all()
        except Exception:
            log.exception("MCP background sync failed")

    async def sync_init(self) -> list[MCPToolSchema]:
        await self._connect_all()
        return await self._discover_all()

    async def _connect_all(self) -> None:
        for name, client in self._clients.items():
            try:
                await client.connect()
            except Exception:
                log.warning("MCP connect failed: %s", name, exc_info=True)

    async def _discover_all(self) -> list[MCPToolSchema]:
        all_tools: list[MCPToolSchema] = []
        for server_name, client in self._clients.items():
            try:
                tools = await client.list_tools()
                for t in tools:
                    self._tool_to_server[t.name] = server_name
                all_tools.extend(tools)
            except Exception:
                log.warning("MCP tool discovery failed: %s", server_name, exc_info=True)
        return all_tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        server_name = self._tool_to_server.get(name)
        if not server_name:
            return f"Error: tool '{name}' not found on any MCP server"
        try:
            return await self._clients[server_name].call_tool(name, arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    def make_tool_callable(self, schema: MCPToolSchema) -> ToolCallable:
        return ToolCallable(self, schema.name, schema.description or schema.name)

    def build_tools(self) -> list:
        """从缓存 schemas 构建可直接挂载到 Agent 的 ToolInfo 列表。"""
        from runtime.core.types import tool_from_info
        tools = []
        for schema in self.get_cached_tools():
            callable_obj = ToolCallable(self, schema.name, schema.description or schema.name)
            tools.append(tool_from_info({
                "name": schema.name,
                "description": schema.description or schema.name,
                "args_schema": schema.input_schema if isinstance(schema.input_schema, dict)
                               else {"type": "object", "properties": {}},
                "func": callable_obj,
            }))
        return tools

    async def close_all(self) -> None:
        for client in self._clients.values():
            await client.close()
