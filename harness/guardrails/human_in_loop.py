"""护栏 — 集成到 Agent 中的输入/输出验证器。

人工审批工具调用的门控机制。"""

from typing import Any, Optional


class HumanInLoop:
    """人工审批门控：只读工具自动放行，写入工具需人工确认。"""

    def __init__(self, auto_approve_readonly: bool = True):
        self.auto_approve_readonly = auto_approve_readonly
        self.readonly_tools = {"read_file", "list_directory", "get_workspace_info", "get_current_time"}

    def should_approve(self, tool_name: str, args: dict) -> bool:
        """判断工具调用是否应放行。只读工具自动放行，其余需用户确认。"""
        if self.auto_approve_readonly and tool_name in self.readonly_tools:
            return True
        print(f"\n[HITL] Tool: {tool_name}({args})")
        choice = input("  Approve? (y/n): ").strip().lower()
        return choice in ("y", "yes")
