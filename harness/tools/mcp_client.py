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


class MCPClientManager:
    """Manages multiple MCP server connections and provides unified tool access."""

    def __init__(self):
        self._clients: dict[str, MCPClient] = {}
        self._tool_to_server: dict[str, str] = {}

    def add_server(self, name: str, command: str, args: list[str]):
        info = MCPServerInfo(name=name, command=command, args=args)
        self._clients[name] = MCPClient(info)

    async def connect_all(self):
        for name, client in self._clients.items():
            await client.connect()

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
        return all_tools

    async def call_tool(self, name: str, arguments: dict = None) -> str:
        server_name = self._tool_to_server.get(name)
        if not server_name:
            return f"Error: tool '{name}' not found on any MCP server"
        client = self._clients[server_name]
        try:
            return await client.call_tool(name, arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    async def close_all(self):
        for client in self._clients.values():
            await client.close()
