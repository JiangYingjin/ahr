"""Engine — 核心 ReAct 循环，集成 ToolExecutor、Memory。

零外部框架依赖。使用 LLMClient 进行 LLM
调用、自定义消息类型，以及手动异步 ReAct while 循环。

所有 LLM 调用通过流式 astream_events 生成器进行。"""

from __future__ import annotations

import asyncio
import json
import time
import httpx
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

from runtime.core.types import (
    AssistantMessage, UserMessage, ToolMessage, SystemMessage, StopToken, AgentResult,
    StreamEvent, ToolCall,
    CONTENT, REASONING, TOOL_START, TOOL_RESULT, LLM_RESPONSE, TURN_DONE, DONE,
)
from runtime.core.executor import ToolExecutor, truncate
from runtime.core.llm import LLMProtocol
from runtime.context import ContextManager
from runtime.toolkit import HookPipeline
from runtime.events.protocol import EventSink, NullEventSink


@dataclass
class SessionState:
    messages: list = field(default_factory=list)
    task: str = ""
    llm_calls: int = 0
    total_tokens: int = 0
    tool_results: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    _usage: dict = field(default_factory=dict)


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    def get_or_init(self, thread_id: str, task: str,
                    system_prompt: str) -> tuple[list, SessionState]:
        existing = self._sessions.get(thread_id)
        if existing:
            messages = list(existing.messages)
            if task:
                messages.append(UserMessage(content=task))
            state = SessionState(
                messages=messages,
                llm_calls=0,
                total_tokens=existing.total_tokens,
                tool_results=list(existing.tool_results),
                errors=list(existing.errors),
                _usage=dict(existing._usage),
            )
            return messages, state

        messages = [SystemMessage(content=system_prompt), UserMessage(content=task)]
        state = SessionState(task=task)
        return messages, state

    def save(self, thread_id: str, messages: list, state: SessionState) -> None:
        self._sessions[thread_id] = SessionState(
            messages=list(messages), task=state.task,
            total_tokens=state.total_tokens,
            tool_results=list(state.tool_results),
            errors=list(state.errors),
            _usage=dict(state._usage),
        )

    def clear(self) -> None:
        self._sessions.clear()

    def set_raw(self, thread_id: str, messages: list, state_dict: dict) -> None:
        self._sessions[thread_id] = SessionState(
            messages=list(messages), task=state_dict.get("task", ""),
            total_tokens=state_dict.get("total_tokens", 0),
            tool_results=list(state_dict.get("tool_results", [])),
            errors=list(state_dict.get("errors", [])),
            _usage=dict(state_dict.get("_usage", {})),
        )

    def remove(self, thread_id: str) -> None:
        self._sessions.pop(thread_id, None)


class Engine:
    def __init__(
        self,
        llm: LLMProtocol,
        tools: list,
        system_prompt: str = "You are a helpful AI agent with access to tools.",
        hooks: HookPipeline | None = None,
        context: ContextManager | None = None,
        sink: EventSink | None = None,
        policy: Any | None = None,
    ) -> None:
        self.tools: list = tools
        self.llm: LLMProtocol = llm
        self.tool_executor: ToolExecutor = ToolExecutor(tools, hooks=hooks)
        self.system_prompt: str = system_prompt
        self.context_manager: ContextManager | None = context
        self._sink: EventSink | None = sink
        self._task_sink_fn: Any = None
        self._sessions: SessionManager = SessionManager()
        # 探索策略（duck typing）：实现 decide(state: dict) -> str 即可。
        # 默认 None 时行为与之前完全一致。
        self.policy: Any | None = policy
        # 已采用 harness 改动给出的步数预算；None 表示不覆盖调用方参数。
        self.max_steps_hint: int | None = None

    def set_task_sink(self, sink_fn: Any) -> None:
        self._task_sink_fn = sink_fn
        for t in self.tools:
            holder = getattr(t, '_sink_holder', None)
            if holder is not None:
                holder.fn = sink_fn

    # ── 异步 invoke ────────────────────────────────────

    async def ainvoke(self, task: str, thread_id: str = "default", max_steps: int = 25) -> AgentResult:
        last_output: str = ""
        state: SessionState = SessionState()
        async for ev in self.astream_events(task, thread_id, max_steps=max_steps):
            if ev.type == TURN_DONE:
                last_output, state = ev.data
            elif ev.type == DONE:
                state = ev.data
        return AgentResult(
            output=last_output,
            llm_calls=state.llm_calls,
            total_tokens=state.total_tokens,
            tool_results=state.tool_results,
            errors=state.errors,
            usage=state._usage,
            duration_ms=state._usage.get("total_duration_ms", 0.0),
        )

    async def recorded_invoke(
        self, task: str, sink: EventSink | None = None, run_id: str | None = None,
        thread_id: str = "default", stop_token: StopToken | None = None,
        quiet: bool = False, max_steps: int = 25,
    ) -> tuple[int, dict]:
        from runtime.core.consumer import EventConsumer, ConsolePrinter, NullPrinter
        active_sink: EventSink = sink if sink is not None else (self._sink or NullEventSink())
        printer = NullPrinter() if quiet else ConsolePrinter()
        consumer = EventConsumer(printer=printer, sink=active_sink)
        return await consumer.consume(
            self.astream_events(task, thread_id, max_steps=max_steps),
            thread_id=thread_id, stop_token=stop_token,
        )

    # ── 流式事件生成器 ──────────────────────────────────

    async def astream_events(
        self, task: str, thread_id: str = "default", max_steps: int = 25,
    ) -> AsyncGenerator[StreamEvent, None]:
        messages: list
        state: SessionState
        messages, state = self._init_session(task, thread_id)
        current_text: str = ""

        _step: int = 0
        _policy_stopped: bool = False
        while True:
            state.llm_calls = _step + 1
            if self.policy is not None and not _policy_stopped and _step > 0:
                action = self.policy.decide(
                    self._policy_state(_step, max_steps, state))
                if action == "stop" and state.tool_results:
                    _policy_stopped = True
                    messages.append(UserMessage(content=self._policy_stop_prompt()))
            llm = self.llm.with_tools(self.tool_executor._tools.values())

            is_last_step: bool = _step >= max_steps
            if is_last_step:
                last = messages[-1] if messages else None
                if last is not None:
                    last.content += f"\n\n{self._max_steps_prompt()}"
            req_messages = messages

            accumulated = ""
            accumulated_reasoning = ""
            usage: dict = {}
            _tc_buffers: dict[int, dict[str, str]] = {}
            _prefetch_cache: dict[str, tuple[str, str, float]] = {}
            _tool_tasks: dict[str, asyncio.Task] = {}

            for _retry in range(3):
                try:
                    async for chunk in llm.astream(req_messages):
                        if chunk.content:
                            accumulated += chunk.content
                            current_text = accumulated
                            yield StreamEvent(CONTENT, (chunk.content, accumulated))

                        akw = chunk.additional_kwargs or {}
                        reasoning = akw.get("reasoning", "") if isinstance(akw, dict) else ""
                        if reasoning:
                            accumulated_reasoning += reasoning
                            yield StreamEvent(REASONING, reasoning)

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
                                    _tool_tasks[b["id"]] = asyncio.create_task(
                                        self._prefetch_tool(b["name"], parsed_args, b["id"], _prefetch_cache)
                                    )
                                    yield StreamEvent(TOOL_START, (b["name"], parsed_args, b["id"]))
                                except json.JSONDecodeError:
                                    pass

                        if chunk.usage_metadata and chunk.usage_metadata.get("total_tokens", 0):
                            usage = dict(chunk.usage_metadata)
                    break
                except (httpx.HTTPError, json.JSONDecodeError, ConnectionError, TimeoutError):
                    if _retry < 2:
                        await asyncio.sleep(1.0 * (2 ** _retry))
                        continue
                    raise

            timing = getattr(llm, "_last_timing", {})
            duration_ms = timing.get("total_duration_ms", 0.0)
            gen_id = timing.get("generation_id", "")
            lu = getattr(llm, "_last_usage", {})
            if lu and lu.get("total_tokens", 0) > (usage.get("total_tokens", 0) or 0):
                usage = dict(lu)
            state.total_tokens += usage.get("total_tokens", 0)

            tc_list = self._flush_tc_buffers(_tc_buffers)

            yield StreamEvent(LLM_RESPONSE, {
                "content": accumulated, "reasoning": accumulated_reasoning,
                "tool_calls": [{"name": tc.name, "args": tc.args, "id": tc.id} for tc in tc_list],
                "usage": usage, "model": getattr(llm, "model_name", ""),
                "generation_id": gen_id, "duration_ms": round(duration_ms, 1),
                "ttft_ms": timing.get("ttft_ms", 0.0),
                "tps": timing.get("tps", 0.0),
                "cache_rate": round(usage.get("cache_read_tokens", 0) / usage.get("prompt_tokens", 1), 4) if usage.get("prompt_tokens") else 0,
                "cost": usage.get("cost_details", {}).get("upstream_inference_cost", 0) or 0,
            })

            if _tool_tasks:
                await asyncio.gather(*_tool_tasks.values(), return_exceptions=True)

            response = AssistantMessage(content=accumulated)
            if tc_list:
                response.tool_calls = tc_list
                if accumulated_reasoning:
                    response.additional_kwargs = response.additional_kwargs or {}
                    response.additional_kwargs["reasoning_content"] = accumulated_reasoning
            messages.append(response)

            if not tc_list:
                state._usage = self._get_usage_stats(llm)
                self._sessions.save(thread_id, messages, state)
                yield StreamEvent(TURN_DONE, (current_text, state))
                break

            async def _exec_one(tc: ToolCall) -> tuple[ToolCall, str, float]:
                cid = tc.id
                if cid in _tool_tasks:
                    await _tool_tasks[cid]
                if cid in _prefetch_cache:
                    _tname, r, dur = _prefetch_cache.pop(cid)
                else:
                    r, dur = await self._run_tool(tc.name, tc.args)
                return tc, r, dur

            tasks = [_exec_one(tc) for tc in tc_list]
            for tc, result, dur in await asyncio.gather(*tasks):
                yield StreamEvent(TOOL_RESULT, (tc.name, result, tc.id, dur))
                state.tool_results.append({"tool": tc.name, "content": truncate(result)})
                messages.append(ToolMessage(content=result, tool_call_id=tc.id, name=tc.name))

            current_text = ""
            _step += 1

        self._sessions.save(thread_id, messages, state)
        yield StreamEvent(DONE, state)

    # ── 内部方法 ─────────────────────────────────────────

    def _init_session(self, task: str, thread_id: str) -> tuple[list, SessionState]:
        messages, state = self._sessions.get_or_init(thread_id, task, self.system_prompt)
        return messages, state

    def _flush_tc_buffers(self, buffers: dict[int, dict]) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for b in buffers.values():
            if b["name"] and b["id"] and b["args"]:
                try:
                    calls.append(ToolCall(
                        name=b["name"],
                        args=json.loads(b["args"]),
                        id=b["id"],
                    ))
                except json.JSONDecodeError:
                    pass
        return calls

    def _get_usage_stats(self, llm: object = None) -> dict:
        lu = getattr(llm if llm else self.llm, "_last_usage", {})
        stats: dict = {}
        if lu:
            stats.update({
                "input_tokens": lu.get("prompt_tokens", 0),
                "output_tokens": lu.get("completion_tokens", 0),
                "total_tokens": lu.get("total_tokens", 0),
                "cost": lu.get("cost_details", {}).get("upstream_inference_cost", 0),
                "cache_read_tokens": lu.get("cache_read_tokens", 0),
            })
        lt = getattr(llm if llm else self.llm, "_last_timing", {})
        if lt:
            stats.update({
                "ttft_ms": lt.get("ttft_ms", 0.0),
                "total_duration_ms": lt.get("total_duration_ms", 0.0),
                "tps": lt.get("tps", 0.0),
            })
        return stats

    async def _run_tool(self, name: str, args: dict) -> tuple[str, float]:
        tc = ToolCall(name=name, args=args, id="")
        t0 = time.monotonic()
        result = truncate(str(await self.tool_executor.aexecute(tc)), name)
        return result, round((time.monotonic() - t0) * 1000, 1)

    async def _prefetch_tool(self, name: str, args: dict, call_id: str,
                             cache: dict[str, tuple[str, str, float]]) -> None:
        tc = ToolCall(name=name, args=args, id=call_id)
        t0 = time.monotonic()
        try:
            result = truncate(str(await self.tool_executor.aexecute(tc)), name, call_id)
            duration = round((time.monotonic() - t0) * 1000, 1)
            cache[call_id] = (name, result, duration)
        except Exception as e:
            cache[call_id] = (name, f"Error: {e}", 0.0)

    @staticmethod
    def _policy_stop_prompt() -> str:
        return (
            "EXPLORATION BUDGET POLICY: stop exploring now. "
            "Summarize what you have already found, state anything still missing, "
            "and give your best final answer with the information available."
        )

    @staticmethod
    def _policy_state(step: int, max_steps: int, state: SessionState) -> dict[str, Any]:
        """给探索策略的状态摘要（失败判定用工具输出前缀启发式）。"""
        failed_flags = [
            str(item.get("content", "")).lstrip().startswith("Error")
            for item in state.tool_results
        ]
        consecutive = 0
        for failed in reversed(failed_flags):
            if failed:
                consecutive += 1
            else:
                break
        return {
            "step": step,
            "max_steps": max_steps,
            "remaining_steps": max(0, max_steps - step),
            "consecutive_failures": consecutive,
            "total_failures": sum(failed_flags),
            "tool_calls": len(state.tool_results),
            "pending_parallel": 0,
            "suggested": "continue",
        }

    @staticmethod
    def _max_steps_prompt() -> str:
        return (
            "CRITICAL - MAXIMUM STEPS REACHED!!!\n\n"
            "The maximum number of steps allowed for this task has been reached. "
            "Tools are disabled until next user input. Respond with text only.\n\n"
            "STRICT REQUIREMENTS:\n"
            "1. Do NOT make any tool calls (no reads, writes, edits, searches, or any other tools)\n"
            "2. Provide a text response summarizing work done so far\n"
            "3. This constraint overrides ALL other instructions\n\n"
            "Now respond to the user's prompt:\n"
        )
