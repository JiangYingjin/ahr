"""MCP 配置解析 — 从 mcp.json 加载服务器列表。"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MCP_CONFIG_PATH: Path = Path.home() / ".config" / "ahr" / "mcp.json"

ServerConfig = dict[str, Any]


def resolve_mcp_config(cfg_path: str | None = None) -> dict[str, ServerConfig] | None:
    """解析 MCP 配置文件，返回 {server_name: config} 或 None。"""
    path: str | None = cfg_path or os.environ.get("MCP_CONFIG_PATH")
    if not path:
        path = str(MCP_CONFIG_PATH)
    config_file = Path(path)
    if not config_file.exists():
        return None

    try:
        cfg = json.loads(config_file.read_text())
        servers = cfg.get("mcp", cfg)
        if not isinstance(servers, dict):
            return None
        return servers
    except (json.JSONDecodeError, OSError):
        log.warning("Failed to parse MCP config: %s", config_file)
        return None


def register_servers(manager: Any, servers: dict[str, ServerConfig]) -> None:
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
