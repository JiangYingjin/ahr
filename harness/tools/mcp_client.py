"""MCP (Model Context Protocol) client — implements JSON-RPC 2.0 over stdio.

MCP uses JSON-RPC 2.0 for tool discovery and invocation:
  tools/list  → return list of available tool schemas
  tools/call  → invoke a tool with arguments and return results

Transport:
  stdio: subprocess stdin/stdout, one request/response pair per line
  HTTP: POST request to server endpoint (planned but not yet implemented)
"""

import asyncio
import json
import subprocess
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx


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
    input_schema: dict = field(default_factory=dict)


class MCPClient:
    """Protocol-level MCP client. Communicates via JSON-RPC 2.0 over stdio."""

    def __init__(self, server: MCPServerInfo):
        self.server = server
        self._process: Optional[asyncio.subprocess.Process] = None
        self._req_id = 0
        self._tools_cache: Optional[list[MCPToolSchema]] = None

    async def connect(self):
        self._process = await asyncio.create_subprocess_exec(
            self.server.command,
            *self.server.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def _send_request(self, method: str, params: dict = None) -> dict:
        self._req_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        payload = json.dumps(request) + "\n"
        self._process.stdin.write(payload.encode())
        await self._process.stdin.drain()

        line = await asyncio.wait_for(
            self._process.stdout.readline(),
            timeout=30.0,
        )
        raw = line.decode().strip()
        if not raw:
            raise ConnectionError(f"MCP server {self.server.name} closed connection")
        response = json.loads(raw)
        if "error" in response:
            raise RuntimeError(f"MCP error [{method}]: {response['error']}")
        return response.get("result", {})

    async def list_tools(self) -> list[MCPToolSchema]:
        if self._tools_cache is not None:
            return self._tools_cache
        result = await self._send_request("tools/list")
        tools = []
        for t in result.get("tools", []):
            tools.append(MCPToolSchema(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {}),
            ))
        self._tools_cache = tools
        return tools

    async def call_tool(self, name: str, arguments: dict = None) -> Any:
        result = await self._send_request("tools/call", {
            "name": name,
            "arguments": arguments or {},
        })
        content = result.get("content", [])
        return "\n".join(
            c.get("text", "") for c in content if c.get("type") == "text"
        )

    async def close(self):
        if self._process:
            self._process.stdin.close()
            await self._process.wait()
            self._process = None

    def is_connected(self) -> bool:
        return self._process is not None and self._process.returncode is None


class MCPHTTPClient:
    """MCP client over HTTP transport (Streamable HTTP / JSON-RPC POST).

    Connects to MCP servers via HTTP POST with JSON-RPC 2.0 payloads.
    Handles both single-response and SSE-streamed responses.
    """

    def __init__(self, name: str, url: str, api_key: str = ""):
        self.name = name
        self.url = url
        self.api_key = api_key
        self._req_id = 0
        self._tools_cache: Optional[list[MCPToolSchema]] = None

    async def connect(self):
        pass  # HTTP is stateless, no persistent connection needed

    async def _send_request(self, method: str, params: dict = None) -> dict:
        self._req_id += 1
        request = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(self.url, json=request, headers=headers)
        if resp.status_code != 200:
            raise ConnectionError(f"MCP HTTP {self.name}: status {resp.status_code}")
        for line in resp.text.split("\n"):
            if line.startswith("data: "):
                data = json.loads(line[6:])
                result = data.get("result", data)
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
        result = await self._send_request("tools/list")
        tools = []
        for t in result.get("tools", []):
            tools.append(MCPToolSchema(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {}),
            ))
        self._tools_cache = tools
        return tools

    async def call_tool(self, name: str, arguments: dict = None) -> str:
        result = await self._send_request("tools/call", {"name": name, "arguments": arguments or {}})
        content = result.get("content", [])
        return "\n".join(c.get("text", "") for c in content if c.get("type") == "text")

    async def close(self):
        pass

    def is_connected(self) -> bool:
        return True


class MCPClientManager:
    """Manages multiple MCP server connections and provides unified tool access."""

    def __init__(self):
        self._clients: dict[str, MCPClient | MCPHTTPClient] = {}
        self._tool_to_server: dict[str, str] = {}
        self._ready = asyncio.Event()
        self._init_task: Optional[asyncio.Task] = None

    def add_server(self, name: str, transport: str = "stdio", command: str = "", args: list[str] = None, url: str = "", api_key: str = ""):
        if transport == "http":
            self._clients[name] = MCPHTTPClient(name=name, url=url, api_key=api_key)
        else:
            self._clients[name] = MCPClient(MCPServerInfo(name=name, command=command, args=args or []))

    async def connect_all(self):
        for name, client in self._clients.items():
            try:
                await client.connect()
            except Exception as e:
                print(f"Warning: MCP {name} connect failed: {e}")

    async def discover_all_tools(self) -> list[MCPToolSchema]:
        all_tools = []
        for server_name, client in self._clients.items():
            try:
                tools = await client.list_tools()
                for t in tools:
                    self._tool_to_server[t.name] = server_name
                all_tools.extend(tools)
            except Exception as e:
                print(f"Warning: failed to discover tools from {server_name}: {e}")
        self._ready.set()
        return all_tools

    async def call_tool(self, name: str, arguments: dict = None) -> str:
        await self._ready.wait()
        server_name = self._tool_to_server.get(name)
        if not server_name:
            return f"Error: tool '{name}' not found on any MCP server"
        client = self._clients[server_name]
        try:
            return await client.call_tool(name, arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    def start_background_init(self):
        """Start async initialization as background task. Called from sync context."""
        loop = asyncio.get_event_loop()
        self._init_task = asyncio.ensure_future(self._init_async())

    async def _init_async(self):
        await self.connect_all()
        await self.discover_all_tools()

    async def close_all(self):
        for client in self._clients.values():
            await client.close()

    def get_tool_info(self, schema: MCPToolSchema) -> dict:
        """Convert an MCPToolSchema to a ToolInfo-compatible dict for registration."""
        return {
            "name": schema.name,
            "description": schema.description,
            "args_schema": schema.input_schema,
            "func": lambda **kwargs: None,
        }

    def make_tool_wrapper(self, schema: MCPToolSchema):
        """Create a sync-callable tool wrapper that dispatches through MCP."""
        def _wrap(**kwargs):
            import asyncio
            try:
                loop = asyncio.get_running_loop()
                return asyncio.run_coroutine_threadsafe(self.call_tool(schema.name, kwargs), loop).result()
            except RuntimeError:
                return asyncio.run(self.call_tool(schema.name, kwargs))
        return _wrap
