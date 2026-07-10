"""Agent Runtime — core ReAct loop with integrated ToolExecutor, Memory, Guardrails.

Replaces LangGraph's built-in ToolNode with a custom ToolExecutor.
Integrates Memory, Context Engineering, and Guardrails into the loop.
"""

from typing import Any, Optional
from langgraph.graph import StateGraph, START, END
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver

from harness.core.state import AgentState
from harness.tools.executor import ToolExecutor


class AgentRuntime:
    def __init__(
        self,
        tools: list[BaseTool],
        llm: BaseChatModel,
        checkpointer: Optional[BaseCheckpointSaver] = None,
        system_prompt: str = "You are a helpful AI agent with access to tools.",
        context_manager: Optional[Any] = None,
        memory_manager: Optional[Any] = None,
        input_validator: Optional[Any] = None,
        output_validator: Optional[Any] = None,
        sandbox: Optional[Any] = None,
    ):
        self.llm = llm
        self.tool_executor = ToolExecutor(tools)
        self.checkpointer = checkpointer or MemorySaver()
        self.system_prompt = system_prompt
        self.context_manager = context_manager
        self.memory_manager = memory_manager
        self.input_validator = input_validator
        self.output_validator = output_validator
        self.sandbox = sandbox
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        graph.add_node("agent", self._call_model)
        graph.add_node("tools", self._execute_tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent",
            self._should_continue,
            {"continue": "tools", "end": END},
        )
        graph.add_edge("tools", "agent")

        return graph.compile(checkpointer=self.checkpointer)

    def _call_model(self, state: AgentState) -> dict:
        messages = list(state["messages"])

        if not any(getattr(m, "type", "") == "system" for m in messages):
            messages = [("system", self.system_prompt)] + messages

        if self.memory_manager:
            memories = self.memory_manager.get_recent(thread_id=state.get("_thread_id", "default"))
            if memories:
                context = "\n".join(f"- {m}" for m in memories)
                messages.append(("system", f"Relevant past context:\n{context}"))

        if self.context_manager:
            messages = self.context_manager.trim_messages(messages)

        if self.input_validator:
            for m in messages:
                content = m.content if isinstance(m.content, str) else ""
                valid, msg = self.input_validator.validate(content)
                if not valid:
                    return {
                        "messages": [AIMessage(content=f"[Input blocked] {msg}")],
                        "step_count": state.get("step_count", 0) + 1,
                        "total_tokens": state.get("total_tokens", 0),
                        "errors": state.get("errors", []) + [msg],
                    }

        llm_with_tools = self.llm.bind_tools(self.tool_executor._tools.values())
        response = llm_with_tools.invoke(messages)
        usage = getattr(response, "usage_metadata", {}) or {}
        tokens = usage.get("total_tokens", 0)

        if self.output_validator:
            if isinstance(response, AIMessage) and not getattr(response, "tool_calls", None):
                valid, msg = self.output_validator.validate(response.content)
                if not valid:
                    return {
                        "messages": [AIMessage(content=f"[Output blocked] {msg}")],
                        "step_count": state.get("step_count", 0) + 1,
                        "total_tokens": state.get("total_tokens", 0) + tokens,
                        "errors": state.get("errors", []) + [msg],
                    }

        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
            "total_tokens": state.get("total_tokens", 0) + tokens,
        }

    def _execute_tools(self, state: AgentState) -> dict:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return {}

        tool_msgs = self.tool_executor.to_tool_messages(last)
        results = []
        for msg in tool_msgs:
            results.append({"tool": msg.name, "content": msg.content[:200]})

        # async trigger: kick off background summarization after tools execute
        updated_messages = list(state["messages"]) + tool_msgs
        if self.context_manager:
            self.context_manager.schedule_summarize(updated_messages)

        return {
            "messages": tool_msgs,
            "tool_results": state.get("tool_results", []) + results,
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
            self._initial_state(task, thread_id),
            config,
        )
        return final_state

    async def astream(
        self,
        task: str,
        thread_id: str = "default",
        recursion_limit: int = 30,
    ):
        """Stream intermediate states for real-time TUI updates.

        Yields (node_name, state) tuples after each node execution.
        """
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": recursion_limit,
        }
        async for event in self.graph.astream(
            self._initial_state(task, thread_id),
            config,
        ):
            for node_name, state in event.items():
                yield node_name, state

    async def astream_tokens(
        self,
        task: str,
        thread_id: str = "default",
        recursion_limit: int = 30,
    ):
        """Stream token-by-token for real-time TUI rendering.

        Yields event types:
          "token"   → (token_text, accumulated_text)
          "tool_call" → (tool_name, args)
          "tool_result" → (tool_name, content)
          "error"   → (error_message)
          "done"    → (final_state)
        """
        from langchain_core.messages import AIMessageChunk

        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": recursion_limit,
        }
        state = self._initial_state(task, thread_id)
        current_text = ""
        in_tool = False

        async for event in self.graph.astream_events(
            state,
            config,
            version="v2",
        ):
            kind = event.get("event", "")

            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk", None)
                if isinstance(chunk, AIMessageChunk):
                    text = chunk.content or ""
                    if isinstance(text, list):
                        text = "".join(b.get("text", "") for b in text if isinstance(b, dict))
                    if text:
                        current_text += text
                        yield "token", (text, current_text)

            elif kind == "on_chain_start":
                node = event.get("name", "") or event.get("metadata", {}).get("langgraph_node", "")
                if node == "tools":
                    in_tool = True
                elif node == "agent" and in_tool:
                    in_tool = False
                    current_text = ""

            elif kind == "on_chain_end":
                node = event.get("name", "") or event.get("metadata", {}).get("langgraph_node", "")
                if node == "agent":
                    final_state = event.get("data", {}).get("output", {}) or state
                    yield "agent_done", (current_text, final_state)

            elif kind == "on_tool_start":
                tool_input = event.get("data", {}).get("input", "")
                if isinstance(tool_input, dict):
                    tool_name = tool_input.get("name", event.get("name", "?"))
                    tool_args = tool_input.get("args", {})
                else:
                    tool_name = event.get("name", "?")
                    tool_args = {}
                yield "tool_start", (tool_name, tool_args)

            elif kind == "on_tool_end":
                output = event.get("data", {}).get("output", "")
                tool_name = event.get("name", "?")
                content = str(output)[:2000]
                yield "tool_end", (tool_name, content)

        yield "done", state

    def _initial_state(self, task: str, thread_id: str) -> dict:
        return {
            "messages": [HumanMessage(content=task)],
            "task": task,
            "_thread_id": thread_id,
            "step_count": 0,
            "total_tokens": 0,
            "tool_results": [],
            "errors": [],
        }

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
            {
                "messages": [HumanMessage(content=task)],
                "task": task,
                "_thread_id": thread_id,
                "step_count": 0,
                "total_tokens": 0,
                "tool_results": [],
                "errors": [],
            },
            config,
        )
        return final_state
