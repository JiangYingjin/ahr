"""Agent — 核心 ReAct 循环，集成 ToolExecutor、Memory、Guardrails。

零外部框架依赖。使用 ChatModel 进行 LLM 调用，
自定义消息类型，以及手动异步 ReAct while 循环。

所有 LLM 调用通过流式 astream_events 生成器进行。
非流式 invoke/ainvoke 从中消费，消除重复路径。"""

import asyncio
import json
from typing import Any, Optional

from harness.core.types import AIMessage, HumanMessage, ToolMessage, SystemMessage
from harness.tools.executor import ToolExecutor


class Agent:
    """Agent 主类：管理 ReAct 循环、工具执行、上下文、记忆与护栏。"""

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
        hooks: Optional[Any] = None,
    ):
        self.tools = tools
        self.llm = llm
        self.tool_executor = ToolExecutor(tools, hooks=hooks)
        self.system_prompt = system_prompt
        self.context_manager = context_manager
        self.memory_manager = memory_manager
        self.input_validator = input_validator
        self.output_validator = output_validator
        self.sandbox = sandbox
        self.subagent_runtime = subagent_runtime
        self._sessions: dict[str, dict] = {}

    # ── 公开 invoke / ainvoke（从 astream_events 消费）────────────────────

    def invoke(self, task: str, thread_id: str = "default", recursion_limit: int = 5) -> dict:
        """同步调用 agent，内部通过 asyncio.run 运行异步流程。"""
        return asyncio.run(self.ainvoke(task, thread_id, recursion_limit))

    async def ainvoke(self, task: str, thread_id: str = "default", recursion_limit: int = 5) -> dict:
        """异步调用 agent，消费 astream_events 直到完成。"""
        async for event_type, data in self.astream_events(task, thread_id, recursion_limit):
            if event_type in ("agent_done", "done"):
                return data[1] if event_type == "agent_done" else data

    # ── 流式事件生成器（供 TUI / CLI 使用）────────────────────────────────

    async def astream_events(
        self,
        task: str,
        thread_id: str = "default",
        recursion_limit: int = 5,
    ):
        """流式事件生成器：产出 token、reasoning、tool_start、tool_result、llm_response、agent_done、done 事件。"""
        messages, state = self._init_session(task, thread_id)
        current_text = ""

        for step in range(recursion_limit):
            state["step_count"] = step + 1

            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)

            if self.input_validator and self._check_input_blocked(messages, state):
                self._sessions[thread_id] = {"messages": messages, "state": state}
                yield "agent_done", ("", state)
                break

            llm = self.llm.bind_tools(self.tool_executor._tools.values())
            accumulated = ""
            usage: dict = {}
            _tc_buffers: dict = {}
            _prefetch_cache: dict = {}
            _tool_tasks: dict = {}
            _yielded_ids: set = set()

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
                    if idx not in _tc_buffers:
                        _tc_buffers[idx] = {"name": "", "args": "", "id": ""}
                    b = _tc_buffers[idx]
                    if tc.get("id"): b["id"] = tc["id"]
                    if tc.get("name"): b["name"] = tc["name"]
                    if tc.get("args"): b["args"] += tc["args"]
                    if (b["name"] and b["id"] and b["args"].strip().startswith("{")
                            and b["args"].strip().endswith("}") and b["id"] not in _tool_tasks):
                        try:
                            parsed_args = json.loads(b["args"])
                            call_id = b["id"]
                            _tool_tasks[call_id] = asyncio.create_task(
                                self._prefetch_tool(b["name"], parsed_args, call_id, _prefetch_cache)
                            )
                            await asyncio.sleep(0.01)
                            yield "tool_start", (b["name"], parsed_args, b["id"])
                        except json.JSONDecodeError:
                            pass

                if chunk.usage_metadata and chunk.usage_metadata.get("total_tokens", 0):
                    usage = dict(chunk.usage_metadata)

            # 从 ChatModel 的最后响应捕获用量（覆盖分块元数据未包含的字段）
            lu = getattr(self.llm, "_last_usage", {})
            if lu and lu.get("total_tokens", 0) > (usage.get("total_tokens", 0) or 0):
                usage = dict(lu)

            state["total_tokens"] += usage.get("total_tokens", 0)
            response = AIMessage(content=accumulated)
            if usage:
                response.usage_metadata = usage

            tc_list = []
            for b in _tc_buffers.values():
                if b["name"] and b["id"] and b["args"]:
                    try:
                        tc_list.append({"name": b["name"], "args": json.loads(b["args"]), "id": b["id"]})
                    except json.JSONDecodeError:
                        pass
            if tc_list:
                response.tool_calls = tc_list

            # 产出完整 LLM 响应用于 JSONL 记录和回放
            yield "llm_response", {
                "content": accumulated,
                "tool_calls": tc_list,
                "usage": usage,
                "model": getattr(self.llm, "model_name", ""),
            }

            if self.output_validator and not tc_list:
                valid, msg = self.output_validator.validate(response.content)
                if not valid:
                    messages.append(AIMessage(content=f"[Output blocked] {msg}"))
                    state["errors"] = state["errors"] + [msg]
                    self._sessions[thread_id] = {"messages": messages, "state": state}
                    yield "agent_done", (current_text, state)
                    break

            messages.append(response)

            if not tc_list:
                state["_usage"] = self._get_usage_stats()
                self._sessions[thread_id] = {"messages": messages, "state": state}
                yield "agent_done", (current_text, state)
                break

            if len(tc_list) > 1:
                async def _exec_one(tc):
                    cid = tc["id"]
                    # 等待预取完成（流式传输期间已启动）
                    if cid in _tool_tasks:
                        await _tool_tasks[cid]
                    if cid in _prefetch_cache:
                        tname, r = _prefetch_cache.pop(cid)
                    else:
                        r = await self._run_tool(tc["name"], tc["args"])
                    return tc, r
                tasks = [_exec_one(tc) for tc in tc_list]
                for tc, result in await asyncio.gather(*tasks):
                    yield "tool_result", (tc["name"], result, tc["id"])
                    state["tool_results"] += [{"tool": tc["name"], "content": result[:2000]}]
                    messages.append(ToolMessage(content=result, tool_call_id=tc["id"], name=tc["name"]))
            else:
                for tc in tc_list:
                    call_id = tc["id"]
                    if call_id in _prefetch_cache:
                        tname, result = _prefetch_cache.pop(call_id)
                    else:
                        result = await self._run_tool(tc["name"], tc["args"])
                    yield "tool_result", (tc["name"], result, call_id)
                    state["tool_results"] += [{"tool": tc["name"], "content": result[:2000]}]
                    messages.append(ToolMessage(content=result, tool_call_id=call_id, name=tc["name"]))

            if self.context_manager:
                self.context_manager.schedule_summarize(messages)
            current_text = ""

        self._sessions[thread_id] = {"messages": messages, "state": state}
        yield "done", state

    # ── 内部方法 ─────────────────────────────────────────────────────────

    def _init_session(self, task: str, thread_id: str):
        """初始化或恢复会话 — 加载历史消息、记忆和状态。"""
        existing = self._sessions.get(thread_id)
        if existing:
            messages = list(existing["messages"])
            if task:
                messages.append(HumanMessage(content=task))
            state = dict(existing["state"])
            state["step_count"] = 0
            return messages, state

        messages = [SystemMessage(content=self.system_prompt), HumanMessage(content=task)]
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
        """检查输入是否被护栏拦截，若拦截则记录错误并返回 True。"""
        for m in messages:
            content = m.content if isinstance(m.content, str) else ""
            valid, msg = self.input_validator.validate(content)
            if not valid:
                messages.append(AIMessage(content=f"[Input blocked] {msg}"))
                state["errors"] = state["errors"] + [msg]
                return True
        return False

    def _get_usage_stats(self) -> dict:
        """获取 LLM 调用用量统计（输入/输出 token、成本、缓存命中）。"""
        lu = getattr(self.llm, "_last_usage", {})
        if lu:
            return {
                "input_tokens": lu.get("prompt_tokens", 0),
                "output_tokens": lu.get("completion_tokens", 0),
                "total_tokens": lu.get("total_tokens", 0),
                "cost": lu.get("cost_details", {}).get("upstream_inference_cost", 0),
                "cache_read_tokens": lu.get("cache_read_tokens", 0),
            }
        return {}

    async def _run_tool(self, name: str, args: dict) -> str:
        """执行工具调用并以字符串形式返回结果。"""
        from harness.tools.executor import ToolCall
        tc = ToolCall(name=name, args=args, id="")
        return str(await asyncio.to_thread(self.tool_executor.execute, tc))

    async def _prefetch_tool(self, name: str, args: dict, call_id: str, cache: dict):
        """预取工具执行结果（流式传输期间提前执行），结果存入缓存。"""
        from harness.tools.executor import ToolCall
        tc = ToolCall(name=name, args=args, id=call_id)
        try:
            result = await asyncio.to_thread(self.tool_executor.execute, tc)
            cache[call_id] = (name, str(result))
        except Exception as e:
            cache[call_id] = (name, f"Error: {e}")
