"""Agent Harness Runtime — Public API.

Usage::

    import ahr
    result = ahr.run("查一下 SKHY 最新股价")
    print(result)

    from ahr import Agent, tool

    @tool
    def my_tool(x: int) -> str:
        ...

    with Agent(tools=[my_tool], model="gpt-4o") as a:
        a.run("do it")
"""
from __future__ import annotations
from typing import Any

from ahr.api import Agent, AgentResult, run as _ahr_run
from runtime import Runtime
from runtime.tools.builtin import (
    read_file, write_file, list_directory, edit_file,
    run_bash, web_search, web_fetch,
)
from runtime.core.types import tool, ToolInfo, ToolCall, StreamEvent


def run(task: str, **kwargs: Any) -> AgentResult:
    """一行执行。等价于 ``Agent(**kwargs).run(task)``。

    Usage::

        import ahr
        result = ahr.run("查一下 SKHY 最新股价")
        print(result.output)
    """
    return _ahr_run(task, **kwargs)


__all__ = [
    "Agent",
    "AgentResult",
    "Runtime",
    "StreamEvent",
    "ToolCall",
    "run",
    "tool", "ToolInfo",
    "read_file", "write_file", "list_directory", "edit_file",
    "run_bash", "web_search", "web_fetch",
]
