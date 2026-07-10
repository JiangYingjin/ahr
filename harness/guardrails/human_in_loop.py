"""Guardrails — input/output validator integrated into AgentRuntime.

Human-in-the-loop gate for tool call approval.
"""

from typing import Any, Optional


class HumanInLoop:
    def __init__(self, auto_approve_readonly: bool = True):
        self.auto_approve_readonly = auto_approve_readonly
        self.readonly_tools = {"read_file", "list_directory", "get_workspace_info", "get_current_time"}

    def should_approve(self, tool_name: str, args: dict) -> bool:
        if self.auto_approve_readonly and tool_name in self.readonly_tools:
            return True
        print(f"\n[HITL] Tool: {tool_name}({args})")
        choice = input("  Approve? (y/n): ").strip().lower()
        return choice in ("y", "yes")
