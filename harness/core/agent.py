"""Agent Runtime — core ReAct loop with integrated ToolExecutor, Memory, Guardrails.

Replaces LangGraph's built-in ToolNode with a custom ToolExecutor.
Integrates Memory, Context Engineering, and Guardrails into the loop.
Supports concurrent tool execution during LLM streaming.
"""

import asyncio
import json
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
        subagent_runtime: Optional[Any] = None,
    ):
        self.tools = tools
        self.llm = llm
        self.tool_executor = ToolExecutor(tools)
        self.checkpointer = checkpointer
        self.system_prompt = system_prompt
        self.context_manager = context_manager
        self.memory_manager = memory_manager
        self.input_validator = input_validator
        self.output_validator = output_validator
        self.sandbox = sandbox
        self.subagent_runtime = subagent_runtime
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
        accumulated = ""
        tool_name = tool_args = tool_id = ""
        usage = {}
        for chunk in llm_with_tools.stream(messages):
            if hasattr(chunk, "message"):
                chunk = chunk.message
            content = getattr(chunk, "content", "") or ""
            if content:
                accumulated += content
            for tc in getattr(chunk, "tool_call_chunks", []) or []:
                if tc.get("name"):
                    tool_name = tc["name"]
                if tc.get("args"):
                    tool_args += tc["args"]
                if tc.get("id"):
                    tool_id = tc["id"]
            um = getattr(chunk, "usage_metadata", {}) or {}
            if um.get("total_tokens", 0):
                usage = dict(um)
        response = AIMessage(content=accumulated, usage_metadata=usage or None)
        if tool_name and tool_id:
            try:
                response.tool_calls = [{"name": tool_name, "args": json.loads(tool_args), "id": tool_id}]
            except json.JSONDecodeError:
                pass
        tokens = usage.get("total_tokens", 0) or 0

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
            results.append({"tool": msg.name, "content": msg.content[:2000]})
        updated_messages = list(state["messages"]) + tool_msgs
        if self.context_manager:
            self.context_manager.schedule_summarize(updated_messages)
        return {"messages": tool_msgs, "tool_results": state.get("tool_results", []) + results}

    def _should_continue(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "continue"
        return "end"

    async def astream_tokens(
        self,
        task: str,
        thread_id: str = "default",
        recursion_limit: int = 30,
    ):
        from langchain_core.messages import ToolMessage

        messages = list(self._initial_state(task, thread_id)["messages"])
        if not any(getattr(m, "type", "") == "system" for m in messages):
            messages = [("system", self.system_prompt)] + messages

        if self.memory_manager:
            memories = self.memory_manager.get_recent(thread_id=thread_id)
            if memories:
                context = "\n".join(f"- {m}" for m in memories)
                messages.append(("system", f"Relevant past context:\n{context}"))

        state = {
            "task": task, "step_count": 0, "total_tokens": 0,
            "tool_results": [], "errors": [], "_usage": {},
        }
        current_text = ""

        for step in range(recursion_limit):
            state["step_count"] = step + 1

            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)

            if self.input_validator:
                blocked = False
                for m in messages:
                    content = m.content if isinstance(m.content, str) else ""
                    valid, msg = self.input_validator.validate(content)
                    if not valid:
                        messages.append(AIMessage(content=f"[Input blocked] {msg}"))
                        state["errors"] = state["errors"] + [msg]
                        blocked = True
                        break
                if blocked:
                    yield "agent_done", ("", state)
                    break

            llm_with_tools = self.llm.bind_tools(self.tool_executor._tools.values())
            accumulated = ""
            tool_name = tool_args = tool_id = ""
            usage: dict = {}
            _pending_calls: dict = {}
            _prefetched: dict = {}
            _running: dict = {}
            _yielded: set = set()

            async for chunk in llm_with_tools.astream(messages):
                if hasattr(chunk, "message"):
                    chunk = chunk.message
                text = chunk.content or ""
                if isinstance(text, list):
                    text = "".join(b.get("text", "") for b in text if isinstance(b, dict))
                if text:
                    accumulated += text
                    current_text = accumulated
                    yield "token", (text, accumulated)

                akw = getattr(chunk, "additional_kwargs", {}) or {}
                reasoning = akw.get("reasoning", "") if isinstance(akw, dict) else ""
                if reasoning:
                    yield "reasoning", reasoning

                for tc in getattr(chunk, "tool_call_chunks", []) or []:
                    idx = tc.get("index", 0)
                    if idx not in _pending_calls:
                        _pending_calls[idx] = {"name": "", "args": "", "id": ""}
                    pc = _pending_calls[idx]
                    if tc.get("id"): pc["id"] = tc["id"]
                    if tc.get("name"): pc["name"] = tc["name"]
                    if tc.get("args"): pc["args"] += tc["args"]
                    if (pc["name"] and pc["id"] and pc["args"].strip().startswith("{")
                            and pc["args"].strip().endswith("}") and pc["id"] not in _running):
                        try:
                            parsed_args = json.loads(pc["args"])
                            call_id = pc["id"]
                            _running[call_id] = asyncio.create_task(
                                self._prefetch_execute(pc["name"], parsed_args, call_id, _prefetched)
                            )
                            await asyncio.sleep(0.01)
                            yield "tool_start", (pc["name"], parsed_args)
                            if call_id in _prefetched and call_id not in _yielded:
                                tname, tres = _prefetched.pop(call_id)
                                _yielded.add(call_id)
                                yield "tool_result", (tname, tres)
                        except json.JSONDecodeError:
                            pass

                um = getattr(chunk, "usage_metadata", {}) or {}
                if um.get("total_tokens", 0):
                    usage = dict(um)

            # Streaming finished — build final response
            state["total_tokens"] += usage.get("total_tokens", 0)
            response = AIMessage(content=accumulated, usage_metadata=usage or None)
            tc_list = []
            for pc in _pending_calls.values():
                if pc["name"] and pc["id"] and pc["args"]:
                    try:
                        tc_list.append({"name": pc["name"], "args": json.loads(pc["args"]), "id": pc["id"]})
                    except json.JSONDecodeError:
                        pass
            if tc_list:
                response.tool_calls = tc_list

            if self.output_validator and not tc_list:
                valid, msg = self.output_validator.validate(response.content)
                if not valid:
                    messages.append(AIMessage(content=f"[Output blocked] {msg}"))
                    state["errors"] = state["errors"] + [msg]
                    yield "agent_done", (current_text, state)
                    break

            messages.append(response)

            if not tc_list:
                lu = getattr(self.llm, "_last_usage", {})
                if lu:
                    state["_usage"] = {
                        "input_tokens": lu.get("prompt_tokens", 0),
                        "output_tokens": lu.get("completion_tokens", 0),
                        "total_tokens": lu.get("total_tokens", 0),
                        "cost": lu.get("cost_details", {}).get("upstream_inference_cost", 0),
                        "cache_read_tokens": lu.get("cache_read_tokens", 0),
                        "reasoning_tokens": lu.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
                    }
                yield "agent_done", (current_text, state)
                break

            # Execute tools
            for tc in tc_list:
                from harness.tools.executor import ToolCall
                _tc = ToolCall(name=tc["name"], args=tc["args"], id=tc["id"])
                try:
                    _res = await asyncio.to_thread(self.tool_executor.execute, _tc)
                except Exception as e:
                    _res = f"Error: {e}"
                yield "tool_start", (tc["name"], tc["args"])
                yield "tool_result", (tc["name"], _res[:8000])
                state["tool_results"] = state["tool_results"] + [{"tool": tc["name"], "content": str(_res)[:2000]}]
                messages.append(ToolMessage(content=_res[:8000], tool_call_id=tc["id"], name=tc["name"]))

            if self.context_manager:
                self.context_manager.schedule_summarize(messages)

            current_text = ""

        yield "done", state

    async def _prefetch_execute(self, name: str, args: dict, call_id: str, cache: dict):
        from harness.tools.executor import ToolCall
        tc = ToolCall(name=name, args=args, id=call_id)
        try:
            result = await asyncio.to_thread(self.tool_executor.execute, tc)
            cache[call_id] = (name, str(result))
        except Exception as e:
            cache[call_id] = (name, f"Error: {e}")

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
