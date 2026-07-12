"""Agent 模式枚举：PLAN（只读）、AGENT（需确认）、YOLO（全自动）。"""

from enum import Enum, auto


class AgentMode(Enum):
    """Agent 工作模式。"""
    PLAN = auto()
    AGENT = auto()
    YOLO = auto()

    def label(self) -> str:
        """返回模式的显示标签。"""
        return self.name.title()

    def color(self) -> str:
        """返回模式对应的终端颜色名。"""
        return {AgentMode.PLAN: "yellow", AgentMode.AGENT: "green", AgentMode.YOLO: "red"}[self]

    def requires_approval(self) -> bool:
        """返回值：True 表示写/执行操作需要用户批准。"""
        return self == AgentMode.PLAN

    def auto_execute(self) -> bool:
        """返回值：True 表示自动执行所有操作。"""
        return self == AgentMode.YOLO

    def next(self):
        """循环切换到下一个模式。"""
        modes = [AgentMode.PLAN, AgentMode.AGENT, AgentMode.YOLO]
        idx = modes.index(self)
        return modes[(idx + 1) % len(modes)]
