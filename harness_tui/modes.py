from enum import Enum, auto


class AgentMode(Enum):
    PLAN = auto()
    AGENT = auto()
    YOLO = auto()

    def label(self) -> str:
        return self.name.title()

    def color(self) -> str:
        return {AgentMode.PLAN: "yellow", AgentMode.AGENT: "green", AgentMode.YOLO: "red"}[self]

    def requires_approval(self) -> bool:
        return self == AgentMode.PLAN

    def auto_execute(self) -> bool:
        return self == AgentMode.YOLO

    def next(self):
        modes = [AgentMode.PLAN, AgentMode.AGENT, AgentMode.YOLO]
        idx = modes.index(self)
        return modes[(idx + 1) % len(modes)]
