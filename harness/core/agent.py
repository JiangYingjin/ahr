"""Agent Runtime — core ReAct loop with ToolExecutor, Memory, Guardrails.

Zero LangChain/LangGraph dependencies. Uses custom LiteChatModel for LLM
calls, custom message types, and a manual async ReAct while loop."""

import asyncio
import json
from typing import Any, Optional

from harness.core.types import AIMessage, AIMessageChunk, HumanMessage, ToolMessage, SystemMessage
from harness.tools.executor import ToolExecutor


class AgentRuntime:
    def __init__(
        self,
        tools: list,
        llm: Any,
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
        self.system_prompt = system_prompt
        self.context_manager = context_manager
        self.memory_manager = memory_manager
        self.input_validator = input_validator
        self.output_validator = output_validator
        self.sandbox = sandbox
        self.subagent_runtime = subagent_runtime

    # ── public invoke / ainvoke ────────────────────────────────────────

    def invoke(self, task: str, thread_id: str = "default", recursion_limit: int = 30) -> dict:
        import asyncio as _a
        return _a.run(self._run(task, thread_id, recursion_limit, stream=False))

    async def ainvoke(self, task: str, thread_id: str = "default", recursion_limit: int = 30) -> dict:
        return await self._run(task, thread_id, recursion_limit, stream=False)

    async def _run(self, task: str, thread_id: str, recursion_limit: int, stream: bool) -> dict:
        messages, state = self._init_state(task, thread_id)
        for step in range(recursion_limit):
            state["step_count"] = step + 1
            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)
            if self.input_validator:
                if self._check_input_blocked(messages, state):
                    return state
            response = await self._call_llm(messages, stream=stream)
            messages.append(response)
            state["total_tokens"] += (getattr(response, "usage_metadata", {}) or {}).get("total_tokens", 0)
            if not getattr(response, "tool_calls", None):
                state["_usage"] = self._build_usage()
                return state
            for tc in response.tool_calls:
                result = await self._execute_one_tool(tc["name"], tc["args"])
                messages.append(ToolMessage(content=result[:8000], tool_call_id=tc["id"], name=tc["name"]))
            if self.context_manager:
                self.context_manager.schedule_summarize(messages)
        return state

    async def _call_llm(self, messages: list, stream: bool = False) -> AIMessage:
        llm = self.llm.bind_tools(self.tool_executor._tools.values())
        if stream:
            async for chunk in llm.astream(messages):
                chunk
            # stream path goes through astream_tokens instead
        msg = await llm.ainvoke(messages)
        return msg

    # ── streaming event generator (used by TUI / CLI) ──────────────────

    async def astream_tokens(
        self,
        task: str,
        thread_id: str = "default",
        recursion_limit: int = 30,
    ):
        messages, state = self._init_state(task, thread_id)
        current_text = ""

        for step in range(recursion_limit):
            state["step_count"] = step + 1
            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)
            if self.input_validator:
                if self._check_input_blocked(messages, state):
                    yield "agent_done", ("", state)
                    break

            llm = self.llm.bind_tools(self.tool_executor._tools.values())
            accumulated = ""
            usage: dict = {}
            _pending_calls: dict = {}
            _prefetched: dict = {}
            _running: dict = {}
            _yielded: set = set()

            async for chunk in llm.astream(messages):
                if chunk.content:
                    accumulated += chunk.content
                    current_text = accumulated
                    yield "token", (chunk.content, accumulated)

                akw = chunk.additional_kwargs or {}
                reasoning = akw.get("reasoning", "") if isinstance(akw, dict) else ""
                if reasoning:
                    yield "reasoning", reasoning

                for tc in chunk.tool_call_chunks or []:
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

                if chunk.usage_metadata and chunk.usage_metadata.get("total_tokens", 0):
                    usage = dict(chunk.usage_metadata)

            # Streaming finished — build final response
            state["total_tokens"] += usage.get("total_tokens", 0)
            response = AIMessage(content=accumulated)
            if usage:
                response.usage_metadata = usage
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
                state["_usage"] = self._build_usage()
                yield "agent_done", (current_text, state)
                break

            for tc in tc_list:
                try:
                    result = await self._execute_one_tool(tc["name"], tc["args"])
                except Exception as e:
                    result = f"Error: {e}"
                yield "tool_start", (tc["name"], tc["args"])
                yield "tool_result", (tc["name"], result[:8000])
                state["tool_results"] = state["tool_results"] + [{"tool": tc["name"], "content": result[:2000]}]
                messages.append(ToolMessage(content=result[:8000], tool_call_id=tc["id"], name=tc["name"]))

            if self.context_manager:
                self.context_manager.schedule_summarize(messages)
            current_text = ""

        yield "done", state

    # ── internals ──────────────────────────────────────────────────────

    def _init_state(self, task: str, thread_id: str):
        messages = [HumanMessage(content=task)]
        if not any(getattr(m, "type", "") == "system" for m in messages):
            messages = [SystemMessage(content=self.system_prompt)] + messages
        if self.memory_manager:
            memories = self.memory_manager.get_recent(thread_id=thread_id)
            if memories:
                context = "\n".join(f"- {m}" for m in memories)
                messages.append(SystemMessage(content=f"Relevant past context:\n{context}"))
        state = {
            "task": task, "step_count": 0, "total_tokens": 0,
            "tool_results": [], "errors": [], "_usage": {},
        }
        return messages, state

    def _check_input_blocked(self, messages: list, state: dict) -> bool:
        for m in messages:
            content = m.content if isinstance(m.content, str) else ""
            valid, msg = self.input_validator.validate(content)
            if not valid:
                messages.append(AIMessage(content=f"[Input blocked] {msg}"))
                state["errors"] = state["errors"] + [msg]
                return True
        return False

    def _build_usage(self) -> dict:
        lu = getattr(self.llm, "_last_usage", {})
        if lu:
            return {
                "input_tokens": lu.get("prompt_tokens", 0),
                "output_tokens": lu.get("completion_tokens", 0),
                "total_tokens": lu.get("total_tokens", 0),
                "cost": lu.get("cost_details", {}).get("upstream_inference_cost", 0),
                "cache_read_tokens": lu.get("cache_read_tokens", 0),
                "reasoning_tokens": lu.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
            }
        return {}

    async def _execute_one_tool(self, name: str, args: dict) -> str:
        from harness.tools.executor import ToolCall
        tc = ToolCall(name=name, args=args, id="")
        return str(await asyncio.to_thread(self.tool_executor.execute, tc))

    async def _prefetch_execute(self, name: str, args: dict, call_id: str, cache: dict):
        from harness.tools.executor import ToolCall
        tc = ToolCall(name=name, args=args, id=call_id)
        try:
            result = await asyncio.to_thread(self.tool_executor.execute, tc)
            cache[call_id] = (name, str(result))
        except Exception as e:
            cache[call_id] = (name, f"Error: {e}")
