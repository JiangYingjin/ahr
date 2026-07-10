from langchain_core.tools import BaseTool


class Orchestrator:
    def __init__(self, tools: list[BaseTool]):
        self.tools = {t.name: t for t in tools}

    def get_tool_names(self) -> list[str]:
        return list(self.tools.keys())

    def get_tool(self, name: str) -> BaseTool:
        return self.tools.get(name)
