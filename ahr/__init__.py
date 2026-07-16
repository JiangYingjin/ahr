"""Agent Harness Runtime — Public API.

Usage::

    from ahr import Agent
    result = Agent().run("查一下 SKHY 最新股价")
    print(result.output)

    # 带自定义工具
    from ahr import Agent, web_search, write_file
    result = Agent(tools=[web_search, write_file]).run("...")
"""
from ahr.api import Agent
from runtime.tools.builtin import (
    read_file, write_file, list_directory, edit_file,
    run_bash, web_search, web_fetch,
)
from runtime.core.types import AgentResult, tool, ToolInfo

__all__ = [
    "Agent",
    "AgentResult",
    "tool", "ToolInfo",
    "read_file", "write_file", "list_directory", "edit_file",
    "run_bash", "web_search", "web_fetch",
]
