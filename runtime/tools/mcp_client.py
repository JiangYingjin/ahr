"""MCP（模型上下文协议）客户端 — stdio / HTTP 双传输，支持后台非阻塞初始化。

传输方式：
  stdio: 子进程 stdin/stdout，每行 JSON-RPC 2.0
  HTTP:  POST 请求 + SSE 流式响应
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

MCP_CACHE_TTL: int = 604800  # 7 天


# ── 数据类 ─────────────────────────────────────────────────


@dataclass
class MCPServerInfo:
    name: str
    command: str
    args: list[str]
    transport: str = "stdio"


@dataclass
class MCPToolSchema:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


# ── 后台 Event Loop ────────────────────────────────────────


class BackgroundLoop:
    """模块级单例：一个常驻守护线程 + asyncio event loop。

    用于提交后台协程（MCP 连接、工具发现），不阻塞主线程。
    线程安全。
    """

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


# ── 磁盘缓存（HTTP 客户端专用）───────────────────────────


class DiskCache:
    """TTL 文件缓存，存储 MCP 工具模式。

    用于避免启动时重复 HTTP 往返。
    """

    def __init__(self, name: str, cache_dir: Path | None = None) -> None:
        cache_dir = cache_dir or Path(
            os.environ.get("MCP_CACHE_DIR", str(Path.home() / ".cache" / "ahr"))
        )
        self._file: Path = cache_dir / f"mcp_{name}_tools.json"

    def load(self) -> list[MCPToolSchema] | None:
        try:
            if not self._file.exists() or self._file.stat().st_size == 0:
                return None
            data = json.loads(self._file.read_text())
            if time.time() - data.get("ts", 0) > MCP_CACHE_TTL:
                return None
            return [MCPToolSchema(**t) for t in data["tools"]]
        except (json.JSONDecodeError, OSError):
            log.warning("Failed to read MCP cache", exc_info=True)
            return None

    def save(self, tools: list[MCPToolSchema]) -> None:
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(
                json.dumps(
                    {
                        "ts": time.time(),
                        "tools": [
                            {
                                "name": t.name,
                                "description": t.description,
                                "input_schema": t.input_schema,
                            }
                            for t in tools
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        except OSError:
            log.warning("Failed to write MCP cache: %s", self._file)


# ── 基础 JSON-RPC 客户端 ──────────────────────────────────


class JsonRpcTransport:
    """JSON-RPC 2.0 传输基类。子类实现具体的收发逻辑。"""

    def __init__(self) -> None:
        self._req_id: int = 0
        self._tools_cache: list[MCPToolSchema] | None = None

    def _build_request(self, method: str, params: dict[str, Any] | None) -> str:
        self._req_id += 1
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": method,
                "params": params or {},
            }
        )

    def _parse_tools(self, result: dict[str, Any]) -> list[MCPToolSchema]:
        return [
            MCPToolSchema(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {}),
            )
            for t in result.get("tools", [])
        ]

    async def connect(self) -> None:
        ...

    async def list_tools(self) -> list[MCPToolSchema]:
        if self._tools_cache is not None:
            return self._tools_cache
        result = await self._request("tools/list")
        self._tools_cache = self._parse_tools(result)
        return self._tools_cache

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        result = await self._request("tools/call", {"name": name, "arguments": arguments or {}})
        return "\n".join(
            c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"
        )

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError

    async def close(self) -> None:
        ...

    def get_cached(self) -> list[MCPToolSchema] | None:
        return self._tools_cache


# ── stdio 客户端 ──────────────────────────────────────────


class StdioMCPClient(JsonRpcTransport):
    """通过子进程 stdin/stdout 通信的 MCP 客户端。"""

    def __init__(self, server: MCPServerInfo) -> None:
        super().__init__()
        self._server: MCPServerInfo = server
        self._process: asyncio.subprocess.Process | None = None

    async def connect(self) -> None:
        self._process = await asyncio.create_subprocess_exec(
            self._server.command,
            *self._server.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._process, "connect() must be called first"
        payload = self._build_request(method, params) + "\n"
        self._process.stdin.write(payload.encode())
        await self._process.stdin.drain()

        line = await asyncio.wait_for(self._process.stdout.readline(), timeout=30.0)
        raw = line.decode().strip()
        if not raw:
            raise ConnectionError(f"MCP server {self._server.name} closed connection")
        response = json.loads(raw)
        if "error" in response:
            raise RuntimeError(f"MCP error [{method}]: {response['error']}")
        return response.get("result", {})

    async def close(self) -> None:
        if self._process:
            self._process.stdin.close()
            await self._process.wait()
            self._process = None

    def is_connected(self) -> bool:
        return self._process is not None and self._process.returncode is None


# ── HTTP 客户端 ───────────────────────────────────────────


class HTTPMCPClient(JsonRpcTransport):
    """通过 HTTP POST + SSE 通信的 MCP 客户端。"""

    def __init__(self, name: str, url: str, api_key: str = "") -> None:
        super().__init__()
        self._name: str = name
        self._url: str = url
        self._api_key: str = api_key
        self._cache: DiskCache = DiskCache(name)

    async def connect(self) -> None:
        cached = self._cache.load()
        if cached:
            self._tools_cache = cached

    def get_cached(self) -> list[MCPToolSchema] | None:
        if self._tools_cache:
            return self._tools_cache
        cached = self._cache.load()
        if cached:
            self._tools_cache = cached
        return self._tools_cache

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = self._build_request(method, params)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(self._url, content=payload, headers=headers)

        if resp.status_code != 200:
            raise ConnectionError(f"MCP HTTP {self._name}: status {resp.status_code}")

        for line in resp.text.split("\n"):
            if line.startswith("data: "):
                obj = json.loads(line[6:])
                result = obj.get("result", obj)
                if "error" in result:
                    raise RuntimeError(f"MCP error [{method}]: {result['error']}")
                return result

        body = resp.json()
        if "error" in body:
            raise RuntimeError(f"MCP error [{method}]: {body['error']}")
        return body.get("result", body)

    async def list_tools(self) -> list[MCPToolSchema]:
        if self._tools_cache is not None:
            return self._tools_cache
        result = await self._request("tools/list")
        self._tools_cache = self._parse_tools(result)
        self._cache.save(self._tools_cache)
        return self._tools_cache


# ── 工具调用包装器（同步桥接）─────────────────────────────


class ToolCallable:
    """同步可调用对象，桥接到异步工具调用。

    复用 BackgroundLoop 的 event loop，避免每次调用创建/销毁 loop。
    """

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


# ── 配置解析 ──────────────────────────────────────────────


MCP_CONFIG_PATHS: list[Path] = [
    Path.home() / ".config" / "ahr" / "mcp.json",
    Path("mcp-config.json"),
]


ServerConfig = dict[str, Any]


def resolve_mcp_config(cfg_path: str | None = None) -> dict[str, ServerConfig] | None:
    """解析 MCP 配置文件，返回 {server_name: config} 或 None。"""
    path: str | None = cfg_path or os.environ.get("MCP_CONFIG_PATH")
    if not path:
        path = next((str(p) for p in MCP_CONFIG_PATHS if p.exists()), None)
    if not path:
        return None

    try:
        cfg = json.loads(Path(path).read_text())
        servers = cfg.get("mcp", cfg)
        if not servers or not isinstance(servers, dict):
            return None
        return servers
    except (json.JSONDecodeError, OSError):
        log.warning("Failed to parse MCP config: %s", path)
        return None


def register_servers(manager: MCPClientManager, servers: dict[str, ServerConfig]) -> None:
    """将配置的服务器注册到 Manager。"""
    for name, opts in servers.items():
        if opts.get("type") == "stdio":
            manager.add_server(
                name,
                transport="stdio",
                command=opts.get("command", ""),
                args=opts.get("args", []),
            )
        else:
            manager.add_server(
                name,
                transport="http",
                url=opts.get("url", ""),
                api_key=opts.get("api_key", ""),
            )


# ── 管理器 ────────────────────────────────────────────────


class MCPClientManager:
    """管理多个 MCP 服务器连接，提供统一的工具注册和调用。"""

    def __init__(self) -> None:
        self._clients: dict[str, JsonRpcTransport] = {}
        self._tool_to_server: dict[str, str] = {}

    def add_server(self, name: str, transport: str = "stdio", **kwargs: Any) -> None:
        if transport == "http":
            self._clients[name] = HTTPMCPClient(
                name=name,
                url=kwargs.get("url", ""),
                api_key=kwargs.get("api_key", ""),
            )
        else:
            self._clients[name] = StdioMCPClient(
                MCPServerInfo(
                    name=name,
                    command=kwargs.get("command", ""),
                    args=kwargs.get("args", []),
                )
            )

    # ── 非阻塞初始化 ──────────────────────────────────────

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

    async def _bg_sync(self) -> None:
        try:
            await self._connect_all()
            await self._discover_all()
        except Exception:
            log.exception("MCP background sync failed")

    # ── 同步初始化（调试用）───────────────────────────────

    async def sync_init(self) -> list[MCPToolSchema]:
        await self._connect_all()
        return await self._discover_all()

    # ── 内部 ──────────────────────────────────────────────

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

    # ── 工具调用 ──────────────────────────────────────────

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

    # ── 清理 ──────────────────────────────────────────────

    async def close_all(self) -> None:
        for client in self._clients.values():
            await client.close()
