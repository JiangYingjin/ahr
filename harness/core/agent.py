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
            results.append({"tool": msg.name, "content": msg.content[:2000]})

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
        """Stream token-by-token with concurrent tool execution.

        Detects tool calls from streaming chunks and launches them immediately
        (before the agent node finishes), so tool results arrive faster.

        Yields event types:
          "token"       → (token_text, accumulated_text)
          "tool_start"  → (tool_name, args)
          "tool_result" → (tool_name, content)
          "agent_done"  → (full_text, state)
          "done"        → (final_state)
        """
        from langchain_core.messages import AIMessageChunk

        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": recursion_limit,
        }
        state = self._initial_state(task, thread_id)
        current_text = ""
        in_tool = False

        # Concurrent tool execution: detect tool calls from stream chunks
        # and launch them before the agent node finishes.
        _pending_calls: dict[str, dict] = {}       # tool_call_id → accumulated data
        _running_tasks: dict[str, asyncio.Task] = {}  # tool_call_id → asyncio task
        _prefetched_results: dict[str, tuple[str, str]] = {}   # tool_call_id → (name, result)
        _yielded_results: set[str] = set()          # tool_call_id already yielded eagerly
        _sub_stream_task: Optional[asyncio.Task] = None  # sub-agent streaming task
        _sub_events: list[tuple] = []               # buffered sub-agent events

        async for event in self.graph.astream_events(
            state,
            config,
            version="v2",
        ):
            kind = event.get("event", "")

            # Check completed prefetch tasks and yield results eagerly
            done_ids = [tid for tid in _prefetched_results if tid not in _yielded_results]
            if done_ids:
                for tid in done_ids:
                    tname, tres = _prefetched_results.pop(tid)
                    _yielded_results.add(tid)
                    yield "tool_result", (tname, tres)

            # Drain sub-agent streaming events
            if _sub_events:
                for sevt in _sub_events:
                    yield sevt
                _sub_events.clear()

            # ── Token streaming + concurrent tool detection ──────────
            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk", None)
                if isinstance(chunk, AIMessageChunk):
                    text = chunk.content or ""
                    if isinstance(text, list):
                        text = "".join(b.get("text", "") for b in text if isinstance(b, dict))
                    if text:
                        current_text += text
                        yield "token", (text, current_text)

                    # Yield reasoning tokens separately (during LLM thinking)
                    akw = getattr(chunk, "additional_kwargs", {}) or {}
                    reasoning = akw.get("reasoning", "") if isinstance(akw, dict) else ""
                    if reasoning:
                        yield "reasoning", reasoning

                    # Detect tool calls from streaming chunks
                    for tcc in getattr(chunk, "tool_call_chunks", []) or []:
                        idx = tcc.get("index", 0)
                        # Accumulate tool call data across chunks
                        if idx not in _pending_calls:
                            _pending_calls[idx] = {"name": "", "args": "", "id": ""}
                        pc = _pending_calls[idx]
                        if tcc.get("id"):
                            pc["id"] = tcc["id"]
                        if tcc.get("name"):
                            pc["name"] = tcc["name"]
                        if tcc.get("args"):
                            pc["args"] += tcc["args"]

                        # Launch tool when we have name + complete JSON args + id
                        if (
                            pc["name"]
                            and pc["id"]
                            and pc["args"].strip().startswith("{")
                            and pc["args"].strip().endswith("}")
                            and pc["id"] not in _running_tasks
                        ):
                            try:
                                parsed_args = json.loads(pc["args"])
                                tool_call_id = pc["id"]
                                # Start prefetch immediately
                                prefetch = asyncio.create_task(
                                    self._prefetch_tool(pc["name"], parsed_args, tool_call_id, _prefetched_results)
                                )
                                _running_tasks[tool_call_id] = prefetch

                                # Brief wait for prefetch (allows tool result to appear right after tool_start)
                                await asyncio.sleep(0.01)

                                # Yield tool_start, then immediately check if prefetch already completed
                                yield "tool_start", (pc["name"], parsed_args)
                                if tool_call_id in _prefetched_results and tool_call_id not in _yielded_results:
                                    tname, tres = _prefetched_results.pop(tool_call_id)
                                    _yielded_results.add(tool_call_id)
                                    yield "tool_result", (tname, tres)
                                # If this is a task tool call, also launch sub-agent streaming
                                if pc["name"] == "task" and self.subagent_runtime:
                                    sub_prompt = parsed_args.get("prompt", parsed_args.get("task", ""))
                                    if sub_prompt:
                                        _sub_stream_task = asyncio.create_task(
                                            self._stream_subagent(sub_prompt, _sub_events)
                                        )
                            except json.JSONDecodeError:
                                pass  # args not complete yet, wait for more chunks

            # ── Node lifecycle ───────────────────────────────────────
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
                    # Extract detailed usage from final agent state
                    msgs = final_state.get("messages", state.get("messages", []))
                    usage = {}
                    for m in reversed(msgs):
                        um = getattr(m, "usage_metadata", None) or {}
                        if um:
                            usage = dict(um)
                            break
                        # Try additional_kwargs (used by LiteChatModel)
                        akw = getattr(m, "additional_kwargs", {}) or {}
                        raw = akw.get("_usage_full", {})
                        if raw:
                            usage = {
                                "input_tokens": raw.get("prompt_tokens", 0),
                                "output_tokens": raw.get("completion_tokens", 0),
                                "total_tokens": raw.get("total_tokens", 0),
                                "cost": raw.get("cost") or raw.get("cost_usd") or 0.0,
                                "cache_read_tokens": raw.get("cache_read_tokens", 0),
                                "reasoning_tokens": raw.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
                            }
                            break
                    # Always enrich with cache_read and cost from LLM's _last_usage
                    lu = getattr(self.llm, "_last_usage", {})
                    if lu:
                        if not usage.get("input_tokens"):
                            usage["input_tokens"] = lu.get("prompt_tokens", 0)
                        if not usage.get("output_tokens"):
                            usage["output_tokens"] = lu.get("completion_tokens", 0)
                        if not usage.get("total_tokens"):
                            usage["total_tokens"] = lu.get("total_tokens", 0)
                        if not usage.get("cache_read_tokens"):
                            usage["cache_read_tokens"] = lu.get("cache_read_tokens", 0)
                        if not usage.get("reasoning_tokens"):
                            usage["reasoning_tokens"] = lu.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
                        if not usage.get("cost"):
                            usage["cost"] = lu.get("cost_details", {}).get("upstream_inference_cost", 0)
                    yield "agent_done", (current_text, {
                        **final_state,
                        "_usage": usage,
                    })

            # ── Tool events (use prefetched result if available) ─────
            elif kind == "on_tool_start":
                tool_name = event.get("name", "?")

            elif kind == "on_tool_end":
                tool_name = event.get("name", "?")
                # Only yield from on_tool_end if we DIDN'T already yield eagerly
                if not _yielded_results:
                    output = event.get("data", {}).get("output", "")
                    yield "tool_result", (tool_name, str(output)[:8000])

        # Await any remaining prefetch tasks
        if _running_tasks:
            await asyncio.gather(*_running_tasks.values(), return_exceptions=True)

        yield "done", state

    async def _stream_subagent(self, prompt: str, event_buffer: list):
        """Run sub-agent and buffer events for the parent event loop."""
        try:
            async for evt, data in self.subagent_runtime.astream(prompt):
                event_buffer.append(("sub_" + evt, data))
        except Exception as e:
            event_buffer.append(("sub_error", str(e)))

    async def _prefetch_tool(
        self, name: str, args: dict, call_id: str, result_cache: dict
    ):
        """Execute a tool concurrently during LLM streaming. Runs in thread pool to avoid blocking."""
        try:
            from harness.tools.executor import ToolCall
            tool_call = ToolCall(name=name, args=args, id=call_id)
            result = await asyncio.to_thread(self.tool_executor.execute, tool_call)
            result_cache[call_id] = (name, result)
        except Exception as e:
            result_cache[call_id] = (name, f"Error: {e}")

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
