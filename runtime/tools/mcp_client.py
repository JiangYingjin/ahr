"""MCP（模型上下文协议）客户端 — 通过 stdio 和 HTTP 实现 JSON-RPC 2.0。

传输方式：
  stdio: 子进程 stdin/stdout，每行一对请求/响应
  HTTP:  POST 请求到服务器端点，支持 SSE 流式响应
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


# ── 后台常驻 Event Loop ───────────────────────────────────

_BG_LOOP: asyncio.AbstractEventLoop | None = None
_BG_THREAD: threading.Thread | None = None


def _bg_loop() -> asyncio.AbstractEventLoop:
    """获取一个常驻后台的 asyncio event loop（模块级单例，线程安全）。"""
    global _BG_LOOP, _BG_THREAD
    if _BG_LOOP is None or _BG_LOOP.is_closed():
        _BG_LOOP = asyncio.new_event_loop()
        _BG_THREAD = threading.Thread(target=_BG_LOOP.run_forever, daemon=True)
        _BG_THREAD.start()
    return _BG_LOOP


@dataclass
class MCPServerInfo:
    """MCP 服务器信息。"""
    name: str
    command: str
    args: list[str]
    transport: str = "stdio"


@dataclass
class MCPToolSchema:
    """MCP 工具模式定义。"""
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


class MCPClient:
    """协议层 MCP 客户端。通过 stdio 使用 JSON-RPC 2.0 通信。"""

    def __init__(self, server: MCPServerInfo) -> None:
        """初始化 MCP 客户端。"""
        self.server: MCPServerInfo = server
        self._process: asyncio.subprocess.Process | None = None
        self._req_id: int = 0
        self._tools_cache: list[MCPToolSchema] | None = None

    async def connect(self) -> None:
        """启动子进程连接到 MCP 服务器。"""
        self._process = await asyncio.create_subprocess_exec(
            self.server.command,
            *self.server.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def _send_request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """发送 JSON-RPC 2.0 请求并等待响应。"""
        self._req_id += 1
        request: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        payload: str = json.dumps(request) + "\n"
        self._process.stdin.write(payload.encode())
        await self._process.stdin.drain()

        line: bytes = await asyncio.wait_for(
            self._process.stdout.readline(),
            timeout=30.0,
        )
        raw: str = line.decode().strip()
        if not raw:
            raise ConnectionError(f"MCP server {self.server.name} closed connection")
        response: dict[str, Any] = json.loads(raw)
        if "error" in response:
            raise RuntimeError(f"MCP error [{method}]: {response['error']}")
        return response.get("result", {})

    async def list_tools(self) -> list[MCPToolSchema]:
        """列出 MCP 服务器提供的所有工具。"""
        if self._tools_cache is not None:
            return self._tools_cache
        result: dict[str, Any] = await self._send_request("tools/list")
        tools: list[MCPToolSchema] = []
        for t in result.get("tools", []):
            tools.append(MCPToolSchema(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {}),
            ))
        self._tools_cache = tools
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """调用 MCP 工具并返回结果。"""
        result: dict[str, Any] = await self._send_request("tools/call", {
            "name": name,
            "arguments": arguments or {},
        })
        content: list[dict[str, Any]] = result.get("content", [])
        return "\n".join(
            c.get("text", "") for c in content if c.get("type") == "text"
        )

    async def close(self) -> None:
        """关闭 MCP 连接。"""
        if self._process:
            self._process.stdin.close()
            await self._process.wait()
            self._process = None

    def is_connected(self) -> bool:
        """检查 MCP 客户端是否已连接。"""
        return self._process is not None and self._process.returncode is None


class MCPHTTPClient:
    """基于 HTTP 传输的 MCP 客户端（Streamable HTTP / JSON-RPC POST）。

    通过 HTTP POST 使用 JSON-RPC 2.0 负载连接到 MCP 服务器。
    处理单次响应和 SSE 流式响应。

    工具模式缓存到磁盘（MCP_CACHE_DIR 或 ~/.cache/agent-harness/）
    以避免启动时重复 HTTP 往返。
    """

    def __init__(self, name: str, url: str, api_key: str = "") -> None:
        """初始化 HTTP MCP 客户端。"""
        self.name: str = name
        self.url: str = url
        self.api_key: str = api_key
        self._req_id: int = 0
        self._tools_cache: list[MCPToolSchema] | None = None
        self._cache_dir: Path = Path(os.environ.get("MCP_CACHE_DIR", str(Path.home() / ".cache" / "ahr")))
        self._cache_file: Path = self._cache_dir / f"mcp_{name}_tools.json"

    async def connect(self) -> None:
        pass  # HTTP 无状态，无需持久连接

    def _load_cache(self) -> list[MCPToolSchema] | None:
        """从磁盘加载缓存的工具模式（1 小时内有效）。"""
        try:
            if not self._cache_file.exists():
                return None
            data: dict[str, Any] = json.loads(self._cache_file.read_text())
            if time.time() - data.get("ts", 0) > 604800:
                return None
            return [MCPToolSchema(**t) for t in data["tools"]]
        except Exception:
            return None

    def _save_cache(self, tools: list[MCPToolSchema]) -> None:
        """将工具模式缓存到磁盘。"""
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._cache_file.write_text(json.dumps({
                "ts": time.time(),
                "name": self.name,
                "url": self.url,
                "tools": [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools],
            }, ensure_ascii=False))
        except Exception:
            pass

    def get_cached(self) -> list[MCPToolSchema] | None:
        """只读磁盘缓存，不触发网络请求。"""
        return self._load_cache()

    async def _send_request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """发送 JSON-RPC 2.0 HTTP 请求。"""
        self._req_id += 1
        request: dict[str, Any] = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        headers: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        async with httpx.AsyncClient(timeout=30) as client:
            resp: httpx.Response = await client.post(self.url, json=request, headers=headers)
        if resp.status_code != 200:
            raise ConnectionError(f"MCP HTTP {self.name}: status {resp.status_code}")
        for line in resp.text.split("\n"):
            if line.startswith("data: "):
                data: dict[str, Any] = json.loads(line[6:])
                result: dict[str, Any] = data.get("result", data)
                if "error" in result:
                    raise RuntimeError(f"MCP error [{method}]: {result['error']}")
                return result
        body: dict[str, Any] = resp.json()
        if "error" in body:
            raise RuntimeError(f"MCP error [{method}]: {body['error']}")
        return body.get("result", body)

    async def list_tools(self) -> list[MCPToolSchema]:
        """列出 HTTP MCP 服务器的工具。"""
        if self._tools_cache is not None:
            return self._tools_cache
        cached: list[MCPToolSchema] | None = self._load_cache()
        if cached:
            self._tools_cache = cached
            return cached
        result: dict[str, Any] = await self._send_request("tools/list")
        tools: list[MCPToolSchema] = []
        for t in result.get("tools", []):
            tools.append(MCPToolSchema(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {}),
            ))
        self._tools_cache = tools
        self._save_cache(tools)
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """通过 HTTP 调用 MCP 工具。"""
        result: dict[str, Any] = await self._send_request("tools/call", {"name": name, "arguments": arguments or {}})
        content: list[dict[str, Any]] = result.get("content", [])
        return "\n".join(c.get("text", "") for c in content if c.get("type") == "text")

    async def close(self) -> None:
        pass

    def is_connected(self) -> bool:
        return True


class MCPClientManager:
    """管理多个 MCP 服务器连接，提供统一的工具访问。"""

    def __init__(self) -> None:
        """初始化 MCP 客户端管理器。"""
        self._clients: dict[str, MCPClient | MCPHTTPClient] = {}
        self._tool_to_server: dict[str, str] = {}

    def add_server(self, name: str, transport: str = "stdio", command: str = "", args: list[str] | None = None, url: str = "", api_key: str = "") -> None:
        """添加一个 MCP 服务器配置。"""
        if transport == "http":
            self._clients[name] = MCPHTTPClient(name=name, url=url, api_key=api_key)
        else:
            self._clients[name] = MCPClient(MCPServerInfo(name=name, command=command, args=args or []))

    def get_cached_tools(self) -> list[MCPToolSchema]:
        """只读各 HTTP 客户端的磁盘缓存，不触发网络。"""
        schemas: list[MCPToolSchema] = []
        for name, client in self._clients.items():
            if isinstance(client, MCPHTTPClient):
                cached = client.get_cached()
                if cached:
                    for t in cached:
                        self._tool_to_server[t.name] = name
                    schemas.extend(cached)
        return schemas

    def background_sync(self) -> None:
        """后台异步连接并发现所有 MCP 服务器，更新磁盘缓存。"""
        loop = _bg_loop()
        asyncio.run_coroutine_threadsafe(self._bg_sync(), loop)

    async def _bg_sync(self) -> None:
        try:
            await self.connect_all()
            await self.discover_all_tools()
        except Exception as e:
            print(f"MCP background sync error: {e}")

    async def connect_all(self) -> None:
        """连接所有已注册的 MCP 服务器。"""
        for name, client in self._clients.items():
            try:
                await client.connect()
            except Exception as e:
                print(f"Warning: MCP {name} connect failed: {e}")

    async def discover_all_tools(self) -> list[MCPToolSchema]:
        """发现所有 MCP 服务器提供的工具。"""
        all_tools: list[MCPToolSchema] = []
        for server_name, client in self._clients.items():
            try:
                tools: list[MCPToolSchema] = await client.list_tools()
                for t in tools:
                    self._tool_to_server[t.name] = server_name
                all_tools.extend(tools)
            except Exception as e:
                print(f"Warning: failed to discover tools from {server_name}: {e}")
        return all_tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """调用指定工具。"""
        server_name: str | None = self._tool_to_server.get(name)
        if not server_name:
            return f"Error: tool '{name}' not found on any MCP server"
        client: MCPClient | MCPHTTPClient = self._clients[server_name]
        try:
            return await client.call_tool(name, arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    async def _init_async(self) -> list[MCPToolSchema]:
        """异步初始化：连接并发现所有工具。"""
        await self.connect_all()
        return await self.discover_all_tools()

    async def close_all(self) -> None:
        """关闭所有 MCP 服务器连接。"""
        for client in self._clients.values():
            await client.close()
