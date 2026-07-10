from typing import Any, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver

from harness.core.state import AgentState


class AgentRuntime:
    def __init__(
        self,
        tools: list[BaseTool],
        llm: BaseChatModel,
        checkpointer: Optional[BaseCheckpointSaver] = None,
        system_prompt: str = "You are a helpful AI agent with access to tools.",
        context_manager: Optional[Any] = None,
    ):
        self.tools = tools
        self.llm = llm.bind_tools(tools)
        self.checkpointer = checkpointer or MemorySaver()
        self.system_prompt = system_prompt
        self.context_manager = context_manager
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        graph.add_node("agent", self._call_model)
        graph.add_node("tools", ToolNode(self.tools))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent",
            self._should_continue,
            {"continue": "tools", "end": END},
        )
        graph.add_edge("tools", "agent")

        return graph.compile(checkpointer=self.checkpointer)

    def _call_model(self, state: AgentState) -> dict:
        messages = state["messages"]
        if not any(isinstance(m, type(messages[0])) for m in messages):
            messages = [("system", self.system_prompt)] + list(messages)

        if self.context_manager:
            messages = self.context_manager.trim_messages(messages)

        response = self.llm.invoke(messages)
        usage = getattr(response, "usage_metadata", {}) or {}
        tokens = usage.get("total_tokens", 0)

        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
            "total_tokens": state.get("total_tokens", 0) + tokens,
        }

    def _should_continue(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "continue"
        return "end"

    async def ainvoke(
        self,
        task: str,
        thread_id: str = "default",
        recursion_limit: int = 30,
    ) -> dict:
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": recursion_limit,
        }
        final_state = await self.graph.ainvoke(
            {"messages": [HumanMessage(content=task)], "task": task},
            config,
        )
        return final_state

    def invoke(
        self,
        task: str,
        thread_id: str = "default",
        recursion_limit: int = 30,
    ) -> dict:
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": recursion_limit,
        }
        final_state = self.graph.invoke(
            {"messages": [HumanMessage(content=task)], "task": task},
            config,
        )
        return final_state
