from dataclasses import dataclass, field
from typing import Any, Protocol

class ToolProtocol(Protocol):
    name: str
    description: str
    def invoke(self, args: dict) -> str: ...


@dataclass
class ToolSchema:
    name: str
    description: str
    parameters: dict
    required: list[str] = field(default_factory=list)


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

    def get_schemas(self) -> list[dict]:
        schemas = []
        for t in self._tools.values():
            args = getattr(t, "args_schema", None)
            if hasattr(args, "schema"):
                args = args.schema()
            schemas.append({"name": t.name, "description": t.description, "parameters": args or {}})
        return schemas

    def execute(self, name: str, **kwargs) -> str:
        tool = self._tools.get(name)
        if not tool:
            return f"Error: tool '{name}' not found"
        try:
            result = tool.invoke(kwargs)
            return str(result)
        except Exception as e:
            return f"Error executing {name}: {e}"
