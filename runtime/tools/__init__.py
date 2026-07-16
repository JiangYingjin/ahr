"""内建工具 — 文件操作、代码执行、网页搜索、技能加载、任务委派、MCP。

使用方式::

    from runtime.tools import read_file, write_file, web_search
    from runtime.tools.mcp import MCPClientManager
"""

from typing import Any

from runtime.tools.builtin import (read_file, write_file, list_directory, edit_file,
                                     run_bash, web_search, web_fetch)
from runtime.tools.builtin.skill import make_skill_tool
from runtime.tools.builtin.task import make_task_tool
from runtime.tools.mcp import MCPClientManager, resolve_mcp_config, register_servers


def default_tools() -> list[Any]:
    """默认工具列表：内建工具 + MCP 发现工具。"""
    tools: list[Any] = [
        read_file, write_file, list_directory, edit_file,
        run_bash,  # web_search, web_fetch — 临时注释以测试 MCP Exa 工具
    ]
    tools.extend(MCPClientManager.discover())
    return tools
