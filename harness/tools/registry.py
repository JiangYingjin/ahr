from typing import Protocol


class ToolProtocol(Protocol):
    name: str
    description: str
    def invoke(self, args: dict) -> str: ...


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolProtocol] = {}

    def register(self, tool: ToolProtocol):
        self._tools[tool.name] = tool

    def register_all(self, tools: list[ToolProtocol]):
        for t in tools:
            self.register(t)

    def get(self, name: str) -> ToolProtocol | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolProtocol]:
        return list(self._tools.values())
