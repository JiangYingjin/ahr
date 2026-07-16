"""Agent — 核心 ReAct 循环，集成 ToolExecutor、Memory、Guardrails。

零外部框架依赖。使用 LLMClient 进行 LLM
调用、自定义消息类型，以及手动异步 ReAct while 循环。

所有 LLM 调用通过流式 astream_events 生成器进行。"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from runtime.core.types import AssistantMessage, UserMessage, ToolMessage, SystemMessage, StopToken
from runtime.toolkit import ToolExecutor, ToolCall, truncate
from runtime.events.protocol import EventSink, NullEventSink


@dataclass
class AgentConfig:
    """Agent 构造配置 — 替代 14 参数散装构造。"""
    llm: Any
    tools: list[Any]
    system_prompt: str = "You are a helpful AI agent with access to tools."
    context: Optional[Any] = None
    hooks: Optional[Any] = None
    guardrails: Optional[Any] = None
    event_sink: Optional[Any] = None


@dataclass
class AgentResult:
    """Agent invoke 的类型化返回值。SubagentResult 已废弃，统一使用此类。"""
    output: str = ""
    llm_calls: int = 0
    total_tokens: int = 0
    tool_results: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    duration_ms: float = 0.0
    prompt: str = ""
    thread_id: str = "main"


class Agent:
    """Agent 主类：异步 ReAct 循环，集成工具调用、记忆、护栏和沙箱。"""
    def __init__(self, config: AgentConfig) -> None:
        self.config: AgentConfig = config
        self.tools: list[Any] = config.tools
        self.llm: Any = config.llm
        self.tool_executor: ToolExecutor = ToolExecutor(config.tools, hooks=config.hooks)
        self.system_prompt: str = config.system_prompt
        self.context_manager: Any = config.context
        self.input_validator: Any = getattr(config.guardrails, "input", None) if config.guardrails else None
        self.output_validator: Any = getattr(config.guardrails, "output", None) if config.guardrails else None
        self._event_sink: Any = config.event_sink
        self._sessions: dict[str, dict] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    # ── 异步 invoke（消费 astream_events） ─────────────────────────

    async def ainvoke(self, task: str, thread_id: str = "default", max_steps: int = 25) -> AgentResult:
        """异步入口：消费 astream_events 并返回 AgentResult。"""
        last_output: str = ""
        state: dict = {}
        async for event_type, data in self.astream_events(task, thread_id, max_steps=max_steps):
            if event_type == "agent_done":
                last_output, state = data
            elif event_type == "done":
                state = data
        return AgentResult(
            output=last_output,
            llm_calls=state.get("llm_calls", 0),
            total_tokens=state.get("total_tokens", 0),
            tool_results=state.get("tool_results", []),
            errors=state.get("errors", []),
            usage=state.get("_usage", {}),
            duration_ms=state.get("_usage", {}).get("total_duration_ms", 0.0),
        )

    async def recorded_invoke(
        self, task: str, sink: EventSink = NullEventSink(), run_dir: Path | None = None,
        thread_id: str = "default", stop_token: StopToken | None = None,
        quiet: bool = False,
    ) -> tuple[int, dict]:
        """运行并自动记录事件到 EventRecorder。替换 AgentRunner._record_stream。"""
        from runtime.events.schema import LLMResponse, ToolResult, AgentDone

        llm_calls: int = 0
        tool_count: int = 0
        tool_ids: dict[str, int] = {}
        tool_args: dict[str, str] = {}
        in_reasoning: bool = False
        stream_started: bool = False
        event_count: int = 0
        meta: dict = {"events": 0, "tool_calls": 0, "last_output": "",
                "prompt_tokens": 0,
                "completion_tokens": 0, "cache_read_tokens": 0,
                "input_tokens": 0, "cache_rate": 0, "cost": 0}
        _first_event_time: float = time.monotonic()
        _print = lambda *a, **kw: None if quiet else print(*a, **kw)

        async for event_type, data in self.astream_events(task, thread_id):
            if stop_token and stop_token.is_set:
                break

            if event_type == "token":
                if in_reasoning:
                    _print("", flush=True); in_reasoning = False
                if not stream_started:
                    _print("  ", end="", flush=True); stream_started = True
                _print(data[0], end="", flush=True)

            elif event_type == "reasoning":
                if not in_reasoning:
                    _print("\n  🧠 ", end="", flush=True); in_reasoning = True
                _print(data, end="", flush=True)

            elif event_type == "tool_start":
                if in_reasoning:
                    _print("", flush=True); in_reasoning = False
                name: str = data[0]
                targs: dict | None = data[1]
                call_id: str = data[2] if len(data) >= 3 else ""
                tool_count += 1
                if call_id:
                    tool_ids[call_id] = tool_count
                    tool_args[call_id] = ", ".join(f"{k}={v!r}" for k, v in (targs or {}).items())
                _print(f"\n\n  🔧 [{tool_count}] {name}({tool_args.get(call_id, '')})", flush=True)

            elif event_type == "tool_result":
                tool_name: str = data[0]
                content: Any = data[1]
                call_id: str = data[2] if len(data) >= 3 else ""
                dur: float = data[3] if len(data) >= 4 else 0.0
                n: int = tool_ids.pop(call_id, tool_count) if call_id else tool_count
                args_str: str = tool_args.pop(call_id, "") if call_id else ""
                _print(f"\n  ✅ [{n}] {tool_name}({args_str})", flush=True)
                for line in str(content)[:200].splitlines():
                    _print(f"     {line}", flush=True)
                if sink:
                    sink.record(ToolResult(content=str(content), tool=tool_name,
                                           tool_call_id=call_id, success=not str(content).startswith("Error"),
                                           duration_ms=dur))
                    event_count += 1
                meta["tool_calls"] += 1

            elif event_type == "llm_response":
                d: dict = data
                llm_calls += 1
                u: dict = d.get("usage", {}) or {}
                meta["prompt_tokens"] += u.get("prompt_tokens", 0)
                meta["completion_tokens"] += u.get("completion_tokens", 0)
                meta["input_tokens"] += u.get("input_tokens", 0)
                meta["cache_read_tokens"] += u.get("cache_read_tokens", 0)
                cd: dict = u.get("cost_details") or {}
                meta["cost"] += cd.get("upstream_inference_cost", 0) or 0
                if sink:
                    sink.record(LLMResponse(
                        content=d.get("content", ""), tool_calls=d.get("tool_calls", []),
                        usage=d.get("usage", {}), model=d.get("model", ""),
                        generation_id=d.get("generation_id", ""),
                        reasoning=d.get("reasoning", ""),
                        duration_ms=d.get("duration_ms", 0.0),
                        ttft_ms=d.get("ttft_ms", 0.0),
                        tps=d.get("tps", 0.0),
                        cache_rate=d.get("cache_rate", 0.0),
                        cost=d.get("cost", 0.0),
                    ))
                    event_count += 1
                    if d.get("tool_calls"):
                        sink.flush()
                meta["events"] = event_count

            elif event_type == "agent_done":
                meta["last_output"], _state = data
                if sink:
                    u: dict = meta
                    sink.record(AgentDone(
                        thread_id=thread_id, events=meta["events"],
                        tool_calls=meta["tool_calls"],
                        total_tokens=u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
                        prompt_tokens=u.get("prompt_tokens", 0),
                        completion_tokens=u.get("completion_tokens", 0),
                        input_tokens=u.get("input_tokens", 0),
                        cache_read_tokens=u.get("cache_read_tokens", 0),
                        cache_rate=round(u.get("cache_read_tokens", 0) / max(u.get("prompt_tokens", 1), 1), 4),
                        cost=u.get("cost", 0),
                        total_duration_ms=round((time.monotonic() - _first_event_time) * 1000, 1),
                        errors=_state.get("errors", []),
                    ))

        meta["total_duration_ms"] = round((time.monotonic() - _first_event_time) * 1000, 1)
        return llm_calls, meta

    # ── 流式事件生成器（供 TUI / CLI 使用） ──────────────────────────

    async def astream_events(
        self,
        task: str,
        thread_id: str = "default",
        max_steps: int = 25,
    ) -> AsyncGenerator[tuple[str, Any], None]:
        """异步 ReAct 主循环，以事件流形式逐步产出 token、工具调用和结果。"""
        messages: list[Any]
        state: dict
        messages, state = await self._init_session(task, thread_id)
        current_text: str = ""

        MAX_STEPS_MSG: AssistantMessage = AssistantMessage(
            content=(
                "CRITICAL - MAXIMUM STEPS REACHED\n\n"
                "The maximum number of steps allowed for this task has been reached. "
                "Tools are disabled until next user input. Respond with text only.\n\n"
                "STRICT REQUIREMENTS:\n"
                "1. Do NOT make any tool calls (no reads, writes, edits, searches, or any other tools)\n"
                "2. MUST provide a text response summarizing work done so far\n"
                "3. This constraint overrides ALL other instructions\n\n"
                "Response must include:\n"
                "- Statement that maximum steps have been reached\n"
                "- Summary of what has been accomplished so far\n"
                "- List of any remaining tasks that were not completed\n"
                "- Recommendations for what should be done next"
            ),
        )

        _step: int = 0
        while True:
            state["llm_calls"] = _step + 1

            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)

            if self.input_validator and self._check_input_blocked(messages, state):
                self._sessions[thread_id] = {"messages": messages, "state": state}
                yield "agent_done", ("", state)
                break

            is_last_step: bool = _step >= max_steps
            if is_last_step:
                llm: Any = self.llm  # no tool schemas — physically can't call tools
                req_messages: list[Any] = messages + [MAX_STEPS_MSG]
            else:
                llm = self.llm.with_tools(self.tool_executor._tools.values())
                req_messages = messages

            accumulated: str = ""
            accumulated_reasoning: str = ""
            usage: dict = {}
            _tc_buffers: dict[int, dict[str, str]] = {}
            _prefetch_cache: dict[str, tuple[str, str, float]] = {}
            _tool_tasks: dict[str, asyncio.Task[None]] = {}

            for _retry in range(3):
                try:
                    async for chunk in llm.astream(req_messages):
                        if chunk.content:
                            accumulated += chunk.content
                            current_text = accumulated
                            yield "token", (chunk.content, accumulated)

                        akw: Any = chunk.additional_kwargs or {}
                        reasoning: str = akw.get("reasoning", "") if isinstance(akw, dict) else ""
                        if reasoning:
                            accumulated_reasoning += reasoning
                            yield "reasoning", reasoning

                        for tc in chunk.tool_call_chunks or []:
                            idx: int = tc.get("index", 0)
                            if idx not in _tc_buffers:
                                _tc_buffers[idx] = {"name": "", "args": "", "id": ""}
                            b: dict[str, str] = _tc_buffers[idx]
                            if tc.get("id"): b["id"] = tc["id"]
                            if tc.get("name"): b["name"] = tc["name"]
                            if tc.get("args"): b["args"] += tc["args"]
                            if (b["name"] and b["id"] and b["args"].strip().startswith("{")
                                    and b["args"].strip().endswith("}") and b["id"] not in _tool_tasks):
                                try:
                                    parsed_args: dict[str, Any] = json.loads(b["args"])
                                    call_id: str = b["id"]
                                    _tool_tasks[call_id] = asyncio.create_task(
                                        self._prefetch_tool(b["name"], parsed_args, call_id, _prefetch_cache)
                                    )
                                    yield "tool_start", (b["name"], parsed_args, b["id"])
                                except json.JSONDecodeError:
                                    pass

                        if chunk.usage_metadata and chunk.usage_metadata.get("total_tokens", 0):
                            usage = dict(chunk.usage_metadata)
                    break  # LLM 流成功，跳出 retry 循环
                except Exception:
                    if _retry < 2:
                        await asyncio.sleep(1.0 * (2 ** _retry))
                        continue
                    raise

            # 从实际使用的 llm 副本读取 timing/usage（with_tools 返回新实例）
            timing: dict = getattr(llm, "_last_timing", {})
            duration_ms: float = timing.get("total_duration_ms", 0.0)
            gen_id: str = timing.get("generation_id", "")
            lu: dict = getattr(llm, "_last_usage", {})
            if lu and lu.get("total_tokens", 0) > (usage.get("total_tokens", 0) or 0):
                usage = dict(lu)
            state["total_tokens"] += usage.get("total_tokens", 0)
            tc_list: list[dict[str, Any]] = []
            for b in _tc_buffers.values():
                if b["name"] and b["id"] and b["args"]:
                    try:
                        tc_list.append({"name": b["name"], "args": json.loads(b["args"]), "id": b["id"]})
                    except json.JSONDecodeError:
                        pass

            # llm_response 在流结束后立即产出，不等 tool prefetch
            yield "llm_response", {
                "content": accumulated,
                "reasoning": accumulated_reasoning,
                "tool_calls": tc_list,
                "usage": usage,
                "model": getattr(llm, "model_name", ""),
                "generation_id": gen_id,
                "duration_ms": round(duration_ms, 1),
                "ttft_ms": timing.get("ttft_ms", 0.0),
                "tps": timing.get("tps", 0.0),
                "cache_rate": round(usage.get("cache_read_tokens", 0) / usage.get("prompt_tokens", 1), 4) if usage.get("prompt_tokens") else 0,
                "cost": usage.get("cost_details", {}).get("upstream_inference_cost", 0) or 0,
            }

            # 等所有 prefetch 完成后再产出 tool_result
            if _tool_tasks:
                await asyncio.gather(*_tool_tasks.values(), return_exceptions=True)

            response: AssistantMessage = AssistantMessage(content=accumulated)
            if tc_list:
                response.tool_calls = tc_list

            if self.output_validator and not tc_list:
                valid: bool
                msg: str
                valid, msg = self.output_validator.validate(response.content)
                if not valid:
                    messages.append(AssistantMessage(content=f"[Output blocked] {msg}"))
                    state["errors"] = state["errors"] + [msg]
                    self._sessions[thread_id] = {"messages": messages, "state": state}
                    yield "agent_done", (current_text, state)
                    break

            messages.append(response)

            if not tc_list:
                state["_usage"] = self._get_usage_stats(llm)
                self._sessions[thread_id] = {"messages": messages, "state": state}
                yield "agent_done", (current_text, state)
                break

            async def _exec_one(tc: dict[str, Any]) -> tuple[dict[str, Any], str, float]:
                cid: str = tc["id"]
                if cid in _tool_tasks:
                    await _tool_tasks[cid]
                if cid in _prefetch_cache:
                    _tname: str
                    r: str
                    dur: float
                    _tname, r, dur = _prefetch_cache.pop(cid)
                else:
                    r, dur = await self._run_tool(tc["name"], tc["args"])
                return tc, r, dur
            tasks: list[asyncio.Task[tuple[dict[str, Any], str, float]]] = [_exec_one(tc) for tc in tc_list]
            for tc, result, dur in await asyncio.gather(*tasks):
                yield "tool_result", (tc["name"], result, tc["id"], dur)
                state["tool_results"] += [{"tool": tc["name"], "content": truncate(result)}]
                messages.append(ToolMessage(content=result, tool_call_id=tc["id"], name=tc["name"]))

            if self.context_manager:
                self.context_manager.schedule_summarize(messages)
            current_text = ""
            _step += 1

        self._sessions[thread_id] = {"messages": messages, "state": state}
        yield "done", state

    # ── 内部方法 ──────────────────────────────────────────────────────

    async def _init_session(self, task: str, thread_id: str) -> tuple[list[Any], dict]:
        """初始化或恢复会话状态。"""
        async with self._lock:
            existing: dict | None = self._sessions.get(thread_id)
            if existing:
                messages: list[Any] = list(existing["messages"])
                if task:
                    messages.append(UserMessage(content=task))
                state: dict = dict(existing["state"])
                state["llm_calls"] = 0
                return messages, state

            messages = [SystemMessage(content=self.system_prompt), UserMessage(content=task)]
            state = {
                "task": task, "llm_calls": 0, "total_tokens": 0,
                "tool_results": [], "errors": [], "_usage": {},
            }
            return messages, state

    def _check_input_blocked(self, messages: list[Any], state: dict) -> bool:
        """检查输入是否被护栏拦截。"""
        for m in messages:
            content: str = m.content if isinstance(m.content, str) else ""
            valid: bool
            msg: str
            valid, msg = self.input_validator.validate(content)
            if not valid:
                messages.append(AssistantMessage(content=f"[Input blocked] {msg}"))
                state["errors"] = state["errors"] + [msg]
                return True
        return False

    def _get_usage_stats(self, llm: Any = None) -> dict:
        """获取最近的 token 用量和耗时统计。"""
        lu: dict = getattr(llm if llm else self.llm, "_last_usage", {})
        stats: dict = {}
        if lu:
            stats.update({
                "input_tokens": lu.get("prompt_tokens", 0),
                "output_tokens": lu.get("completion_tokens", 0),
                "total_tokens": lu.get("total_tokens", 0),
                "cost": lu.get("cost_details", {}).get("upstream_inference_cost", 0),
                "cache_read_tokens": lu.get("cache_read_tokens", 0),
            })
        lt: dict = getattr(llm if llm else self.llm, "_last_timing", {})
        if lt:
            stats.update({
                "ttft_ms": lt.get("ttft_ms", 0.0),
                "total_duration_ms": lt.get("total_duration_ms", 0.0),
                "tps": lt.get("tps", 0.0),
            })
        return stats

    async def _run_tool(self, name: str, args: dict[str, Any]) -> tuple[str, float]:
        """执行单个工具调用，返回 (result, duration_ms)。"""
        tc: ToolCall = ToolCall(name=name, args=args, id="")
        t0: float = time.monotonic()
        result: str = truncate(str(await self.tool_executor.aexecute(tc)), name)
        return result, round((time.monotonic() - t0) * 1000, 1)

    async def _prefetch_tool(self, name: str, args: dict[str, Any], call_id: str, cache: dict[str, tuple[str, str, float]]) -> None:
        """预取工具结果，存入 cache: {call_id: (name, result, duration_ms)}。"""
        tc: ToolCall = ToolCall(name=name, args=args, id=call_id)
        t0: float = time.monotonic()
        try:
            result: str = truncate(str(await self.tool_executor.aexecute(tc)), name, call_id)
            duration: float = round((time.monotonic() - t0) * 1000, 1)
            cache[call_id] = (name, result, duration)
        except Exception as e:
            cache[call_id] = (name, f"Error: {e}")
