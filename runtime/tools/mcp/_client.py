"""MCP 传输层 — JSON-RPC 2.0 over stdio / HTTP。"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from runtime.tools.mcp._models import MCPToolSchema, MCPServerInfo, MCP_CACHE_TTL

log = logging.getLogger(__name__)


class ToolSchemaCache:
    """TTL 文件缓存，存储 MCP 工具模式。避免启动时重复 HTTP 往返。"""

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
            self._file.write_text(json.dumps({
                "ts": time.time(),
                "tools": [{"name": t.name, "description": t.description,
                           "input_schema": t.input_schema} for t in tools],
            }, ensure_ascii=False))
        except OSError:
            log.warning("Failed to write MCP cache: %s", self._file)


class JsonRpcTransport:
    """JSON-RPC 2.0 传输基类。子类实现具体的收发逻辑。"""

    def __init__(self) -> None:
        self._req_id: int = 0
        self._tools_cache: list[MCPToolSchema] | None = None

    def _build_request(self, method: str, params: dict[str, Any] | None) -> str:
        self._req_id += 1
        return json.dumps({"jsonrpc": "2.0", "id": self._req_id,
                           "method": method, "params": params or {}})

    def _parse_tools(self, result: dict[str, Any]) -> list[MCPToolSchema]:
        return [MCPToolSchema(name=t["name"],
                              description=t.get("description", ""),
                              input_schema=t.get("inputSchema", {}))
                for t in result.get("tools", [])]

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
        return "\n".join(c.get("text", "")
                         for c in result.get("content", []) if c.get("type") == "text")

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError

    async def close(self) -> None:
        ...

    def get_cached(self) -> list[MCPToolSchema] | None:
        return self._tools_cache


class StdioMCPClient(JsonRpcTransport):
    """通过子进程 stdin/stdout 通信的 MCP 客户端。"""

    def __init__(self, server: MCPServerInfo) -> None:
        super().__init__()
        self._server: MCPServerInfo = server
        self._process: asyncio.subprocess.Process | None = None

    async def connect(self) -> None:
        self._process = await asyncio.create_subprocess_exec(
            self._server.command, *self._server.args,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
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


class HTTPMCPClient(JsonRpcTransport):
    """通过 HTTP POST + SSE 通信的 MCP 客户端。"""

    def __init__(self, name: str, url: str, api_key: str = "") -> None:
        super().__init__()
        self._name: str = name
        self._url: str = url
        self._api_key: str = api_key
        self._cache: ToolSchemaCache = ToolSchemaCache(name)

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
        headers = {"Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream"}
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
