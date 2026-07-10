from typing import Optional
from langchain_core.tools import BaseTool


class MCPClientManager:
    def __init__(self):
        self._servers: dict[str, dict] = {}
        self._client = None

    async def connect_stdio(self, name: str, command: str, args: list[str]):
        self._servers[name] = {"type": "stdio", "command": command, "args": args}

    async def connect_http(self, name: str, url: str):
        self._servers[name] = {"type": "http", "url": url}

    async def get_all_tools(self) -> list[BaseTool]:
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
            self._client = MultiServerMCPClient()
            for name, cfg in self._servers.items():
                if cfg["type"] == "stdio":
                    self._client.add_server(
                        name,
                        transport="stdio",
                        command=cfg["command"],
                        args=cfg["args"],
                    )
                elif cfg["type"] == "http":
                    self._client.add_server(
                        name,
                        transport="http",
                        url=cfg["url"],
                    )
            tools = await self._client.get_tools()
            return tools
        except ImportError:
            print("Warning: langchain-mcp-adapters not installed. Install with: pip install langchain-mcp-adapters")
            return []
        except Exception as e:
            print(f"Warning: MCP connection failed: {e}")
            return []
