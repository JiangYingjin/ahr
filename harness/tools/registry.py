from dataclasses import dataclass, field
from typing import Any
from langchain_core.tools import BaseTool


@dataclass
class ToolSchema:
    name: str
    description: str
    parameters: dict
    required: list[str] = field(default_factory=list)


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool

    def register_all(self, tools: list[BaseTool]):
        for t in tools:
            self.register(t)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def get_schemas(self) -> list[ToolSchema]:
        schemas = []
        for t in self._tools.values():
            args = t.args_schema.schema() if t.args_schema else {}
            schemas.append(ToolSchema(
                name=t.name,
                description=t.description,
                parameters=args,
                required=list(args.get("required", [])),
            ))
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
