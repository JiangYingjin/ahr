"""MCP 配置解析 — 从 mcp.json 加载服务器列表。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from runtime.settings import settings

if TYPE_CHECKING:
    from runtime.tools.mcp._manager import MCPClientManager

log = logging.getLogger(__name__)

MCP_CONFIG_PATH: Path = settings.mcp_config

ServerConfig = dict[str, Any]


def resolve_mcp_config(cfg_path: str | None = None) -> dict[str, ServerConfig] | None:
    path: str | None = cfg_path or str(MCP_CONFIG_PATH)
    config_file = Path(path)
    if not config_file.exists():
        return None
    try:
        cfg = json.loads(config_file.read_text())
        servers = cfg.get("mcp", cfg)
        if not isinstance(servers, dict) or not servers:
            return None
        return servers
    except (json.JSONDecodeError, OSError):
        log.warning("Failed to parse MCP config: %s", config_file)
        return None


def register_servers(manager: MCPClientManager, servers: dict[str, ServerConfig]) -> None:
    for name, opts in servers.items():
        if opts.get("type") == "stdio":
            manager.add_server(name, transport="stdio",
                               command=opts.get("command", ""),
                               args=opts.get("args", []))
        else:
            manager.add_server(name, transport="http",
                               url=opts.get("url", ""),
                               api_key=opts.get("api_key", ""))
