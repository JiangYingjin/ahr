"""Tool registry for examples and external importers.

Provides a simple ToolRegistry class for collecting and managing tool functions.
"""
from __future__ import annotations

from typing import Callable

from harness.tools.builtin.file_ops import read_file, write_file, list_directory
from harness.tools.builtin.code_exec import run_bash

BUILTIN_TOOLS: list[Callable] = [read_file, write_file, list_directory, run_bash]


class ToolRegistry:
    """Legacy tool registry — wraps a list of tool functions.

    Examples import this class. New code should use harness.core.types.tool
    decorator directly and pass tool lists explicitly.
    """

    def __init__(self):
        self._tools: list[Callable] = list(BUILTIN_TOOLS)

    def register(self, fn: Callable):
        self._tools.append(fn)

    def list(self) -> list[Callable]:
        return self._tools

    def names(self) -> list[str]:
        return [fn._ahr_tool_name if hasattr(fn, "_ahr_tool_name") else fn.__name__
                for fn in self._tools]


__all__ = ["ToolRegistry", "BUILTIN_TOOLS"]
