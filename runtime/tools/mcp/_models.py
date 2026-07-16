"""MCP 数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


MCP_CACHE_TTL: int = 604800  # 7 天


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
