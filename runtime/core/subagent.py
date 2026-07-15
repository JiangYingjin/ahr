"""子 Agent 管理器 — 为委派任务创建子 Agent 实例。"""

import asyncio
import json
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional
from runtime.core.types import AIMessage, HumanMessage, SystemMessage, ToolMessage, tool
from runtime.core.llm import ChatModel
from runtime.toolkit import ToolCall, ToolExecutor
from runtime.context import ContextManager


@dataclass
class SubagentResult:
    """子 Agent 执行结果，包含输出、步数、token 用量和错误信息。"""
    task: str
    output: str
    llm_calls: int
    total_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    tool_log: list[dict] = field(default_factory=list)
    error: Optional[str] = None
    thread_id: str = ""


class SubagentRuntime:
    """用于子 Agent 执行的轻量运行时。

    若提供 event_sink，在 _run() 期间会以独立 thread_id
    发送事件以实现完整可追溯性。
    event_sink 签名: (thread_id, event_dict) → None
    """

    def __init__(self, llm: ChatModel, tools: list,
                 context_manager: Optional[ContextManager] = None,
                 hooks: Optional[Any] = None,
                 event_sink: Optional[Callable] = None):
        """初始化子 Agent 运行时。"""
        self.llm = llm
        self.tool_executor = ToolExecutor(tools, hooks=hooks)
        self.context_manager = context_manager
        self.event_sink = event_sink
        self._worker_counter = 0
        self._worker_lock = threading.Lock()

    def _spawn(self, task: str, tools: list) -> str:
        """原子分配 worker_id 并记录 session_init 事件。"""
        with self._worker_lock:
            self._worker_counter += 1
            worker_id = f"worker_{self._worker_counter}"
        if self.event_sink:
            self.event_sink(worker_id, {
                "type": "session_init", "system_prompt": task,
                "tools": tools,
            })
        return worker_id

    def invoke(self, task: str, recursion_limit: int = 5) -> SubagentResult:
        """同步调用子 Agent 执行任务。"""
        return asyncio.run(self._arun(task, recursion_limit))

    async def ainvoke(self, task: str, recursion_limit: int = 5) -> SubagentResult:
        """异步调用子 Agent 执行任务。"""
        return await self._arun(task, recursion_limit)

    async def astream(self, task: str, recursion_limit: int = 5):
        """异步生成器，产出事件供 TUI 界面展示。"""
        result = None
        try:
            result = await self._arun(task, recursion_limit)
        except Exception as e:
            result = SubagentResult(task=task, output=str(e), llm_calls=0, total_tokens=0, error=str(e))

        for entry in (result.tool_log or []):
            yield "sub_tool_call", (entry["tool"], entry.get("args", {}))
            yield "sub_tool_result", (entry["tool"], entry.get("result", "(done)"))
        yield "sub_done", result

    async def _arun(self, task: str, recursion_limit: int = 5) -> SubagentResult:
        """子 Agent 核心循环：LLM 调用 → 工具执行 → 循环直到完成或达到递归上限。"""
        workspace = os.environ.get("AHR_WORKSPACE",
                                    str(Path.home() / ".local" / "share" / "ahr" / "workspace"))
        wall = os.path.join(workspace, "wall")
        messages = [
            SystemMessage(content=(
                "You are a sub-agent collaborating with other agents. "
                "Write your findings to the shared workspace so other agents can read them. "
                f"Shared workspace: {wall}/  (use write_file to write, read_file to read). "
                "Other agents' outputs are written as .md files in that directory."
            )),
            HumanMessage(content=task),
        ]
        llm_calls = 0
        total_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        input_tokens = 0
        output_tokens = 0
        cache_read_tokens = 0
        cost = 0.0
        tool_log = []
        tool_count = 0
        event_count = 0
        worker_id = self._spawn(task, list(self.tool_executor._tools.keys())) if self.event_sink else ""
        llm_retries = 3
        import time as _time
        _first_event_time = _time.monotonic()

        for _ in range(recursion_limit):
            llm_calls += 1
            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)

            # LLM call with retry and exponential backoff
            response = None
            for retry in range(1 + llm_retries):
                t0 = time.perf_counter()
                llm_with_tools = self.llm.with_tools(self.tool_executor._tools.values())
                try:
                    accumulated = ""
                    accumulated_reasoning = ""
                    _tc_buffers: dict = {}
                    async for chunk in llm_with_tools.astream(messages):
                        if chunk.content:
                            accumulated += chunk.content
                        akw = chunk.additional_kwargs or {}
                        r = akw.get("reasoning", "") if isinstance(akw, dict) else ""
                        if r:
                            accumulated_reasoning += r
                        for tc in chunk.tool_call_chunks or []:
                            idx = tc.get("index", 0)
                            if idx not in _tc_buffers:
                                _tc_buffers[idx] = {"name": "", "args": "", "id": ""}
                            b = _tc_buffers[idx]
                            if tc.get("id"): b["id"] = tc["id"]
                            if tc.get("name"): b["name"] = tc["name"]
                            if tc.get("args"): b["args"] += tc["args"]
                    response = AIMessage(content=accumulated)
                    tc_list = []
                    for b in _tc_buffers.values():
                        if b["name"] and b["id"] and b["args"]:
                            try:
                                tc_list.append({"name": b["name"], "args": json.loads(b["args"]), "id": b["id"]})
                            except json.JSONDecodeError:
                                pass
                    if tc_list:
                        response.tool_calls = tc_list
                    um = getattr(llm_with_tools, "_last_usage", {})
                    if um:
                        response.usage_metadata = {
                            "input_tokens": um.get("prompt_tokens", 0),
                            "output_tokens": um.get("completion_tokens", 0),
                            "total_tokens": um.get("total_tokens", 0),
                        }
                except Exception as e:
                    if retry < llm_retries:
                        wait = (1.0 * (2 ** retry)) + random.uniform(0, 0.5)
                        await asyncio.sleep(wait)
                        continue
                    return SubagentResult(
                        task=task, output=f"LLM error after {llm_retries + 1} retries: {e}",
                            llm_calls=llm_calls, total_tokens=total_tokens,
                        cost=cost, tool_log=tool_log, thread_id=worker_id,
                        error=f"llm_retry_exhausted: {e}",
                    )
                # Check response content for API-level errors
                if response and hasattr(response, "content"):
                    c = (response.content or "").lower()
                    if any(kw in c for kw in ["api error", "provider returned error",
                                               "error\":", "error message", "bad request"]):
                        if retry < llm_retries:
                            wait = (1.0 * (2 ** retry)) + random.uniform(0, 0.5)
                            await asyncio.sleep(wait)
                            continue
                        return SubagentResult(
                            task=task, output=(response.content or "")[:50000],
                        llm_calls=llm_calls, total_tokens=total_tokens,
                            cost=cost, tool_log=tool_log, thread_id=worker_id,
                            error=f"llm_api_error: {(response.content or '')[:200]}",
                        )
                break

            messages.append(response)
            elapsed = (time.perf_counter() - t0) * 1000

            um = getattr(response, "usage_metadata", None) or {}
            if um:
                total_tokens += um.get("total_tokens", 0)
                output_tokens += um.get("output_tokens", 0)
            lu = getattr(llm_with_tools, "_last_usage", {})
            lt = getattr(llm_with_tools, "_last_timing", {})
            if lu:
                prompt_tokens += lu.get("prompt_tokens", 0)
                completion_tokens += lu.get("completion_tokens", 0)
                input_tokens += lu.get("input_tokens", 0)
                cache_read_tokens += lu.get("cache_read_tokens", 0)
                cd = lu.get("cost_details", {})
                if cd:
                    cost += cd.get("upstream_inference_cost", 0)

            # Record llm_response
            if self.event_sink:
                tc = []
                if getattr(response, "tool_calls", None):
                    for t in response.tool_calls:
                        tc.append({"name": t["name"], "args": t.get("args", {}), "id": t.get("id", "")})
                self.event_sink(worker_id, {
                    "type": "llm_response", "content": getattr(response, "content", ""),
                    "reasoning": accumulated_reasoning,
                    "tool_calls": tc, "usage": lu or {},
                    "model": getattr(llm_with_tools, "model_name", ""),
                    "generation_id": lt.get("generation_id", ""),
                    "duration_ms": round(elapsed, 1),
                    "ttft_ms": lt.get("ttft_ms", 0.0),
                    "tps": lt.get("tps", 0.0),
                    "cache_rate": round(lu.get("cache_read_tokens", 0) / lu.get("prompt_tokens", 1), 4) if lu and lu.get("prompt_tokens") else 0,
                    "cost": (lu.get("cost_details", {}) or {}).get("upstream_inference_cost", 0) or 0,
                })
                event_count += 1

            if not getattr(response, "tool_calls", None):
                content = response.content if hasattr(response, "content") else str(response)
                result = SubagentResult(
                    task=task, output=content,
                    llm_calls=llm_calls, total_tokens=total_tokens,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                    cost=cost, tool_log=tool_log, thread_id=worker_id,
                )
                if self.event_sink:
                    cache_rate = round(cache_read_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0
                    self.event_sink(worker_id, {
                        "type": "agent_done", "events": event_count,
                        "tool_calls": len(tool_log),
                        "total_tokens": total_tokens,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "input_tokens": input_tokens,
                        "cache_read_tokens": cache_read_tokens,
                        "cache_rate": cache_rate,
                        "cost": cost,
                        "total_duration_ms": round((_time.monotonic() - _first_event_time) * 1000, 1),
                    })
                return result

            for tc in response.tool_calls:
                tname = tc["name"]
                targs = tc.get("args", {})
                _t0 = _time.monotonic()
                tc_result = self.tool_executor.execute(
                    ToolCall(name=tname, args=targs, id=tc.get("id", ""))
                )
                _dur = round((_time.monotonic() - _t0) * 1000, 1)
                tool_log.append({"tool": tname, "args": targs, "result": tc_result})
                messages.append(ToolMessage(content=tc_result, tool_call_id=tc.get("id", ""), name=tname))

                if self.event_sink:
                    self.event_sink(worker_id, {
                        "type": "tool_result", "content": tc_result,
                        "tool": tname, "tool_call_id": tc.get("id", ""),
                        "success": not tc_result.startswith("Error"),
                        "duration_ms": _dur,
                    })
                    event_count += 1

        result = SubagentResult(
            task=task, output="(reached recursion limit)", llm_calls=llm_calls,
            total_tokens=total_tokens, cost=cost, tool_log=tool_log,
            error="recursion_limit_exceeded", thread_id=worker_id,
        )
        if self.event_sink:
            cache_rate = round(cache_read_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0
            self.event_sink(worker_id, {
                "type": "agent_done", "events": event_count,
                "tool_calls": len(tool_log),
                "total_tokens": total_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "input_tokens": input_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_rate": cache_rate,
                "cost": cost,
                "total_duration_ms": round((_time.monotonic() - _first_event_time) * 1000, 1),
                "errors": ["recursion_limit"],
            })
        return result


def make_task_tool(subagent_runtime: SubagentRuntime):
    """创建一个 `task` 工具（async），用于注册事件流。"""

    @tool
    async def task(prompt: str) -> str:
        """委派复杂子任务给子 Agent 执行。"""
        result = await subagent_runtime.ainvoke(prompt)
        lines = [f"<task state=\"{'completed' if not result.error else 'failed'}\">"]
        lines.append(f"  <task_result>")
        lines.append(f"  {result.output}")
        lines.append(f"  </task_result>")
        if result.tool_log:
            lines.append(f"  <log>")
            for entry in result.tool_log:
                args_str = str(entry.get("args", {}))
                if len(args_str) > 80:
                    args_str = args_str[:80] + "..."
                lines.append(f"    → {entry['tool']}({args_str})")
            lines.append(f"  </log>")
        lines.append(f"</task>")
        return "\n".join(lines)

    return task
