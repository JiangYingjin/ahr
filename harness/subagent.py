"""Sub-agent manager — spawns child Agent instances for delegated tasks."""

import asyncio
import json
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional
from harness.core.types import AIMessage, HumanMessage, SystemMessage, ToolMessage, tool
from harness.llm import ChatModel
from harness.tools.executor import ToolExecutor
from harness.context.manager import ContextManager


@dataclass
class SubagentResult:
    task: str
    output: str
    step_count: int
    total_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    tool_log: list[dict] = field(default_factory=list)
    error: Optional[str] = None
    thread_id: str = ""


class SubagentRuntime:
    """Lightweight Agent for sub-agent execution.

    If event_sink is provided, it's called during _run() to emit
    events with an independent thread_id for full traceability.
    event_sink signature: (thread_id, event_dict) → None
    """

    def __init__(self, llm: ChatModel, tools: list,
                 context_manager: Optional[ContextManager] = None,
                 hooks: Optional[Any] = None,
                 event_sink: Optional[Callable] = None):
        self.llm = llm
        self.tool_executor = ToolExecutor(tools, hooks=hooks)
        self.context_manager = context_manager
        self.event_sink = event_sink
        self._worker_counter = 0
        self._worker_lock = threading.Lock()

    def _spawn(self, task: str, tools: list) -> str:
        """Atomically assign worker_id and record session_init."""
        with self._worker_lock:
            self._worker_counter += 1
            worker_id = f"worker_{self._worker_counter}"
        if self.event_sink:
            self.event_sink(worker_id, {
                "type": "session_init", "system_prompt": task,
                "tools": tools,
            })
        return worker_id

    def _next_worker_id(self) -> str:
        self._worker_counter += 1
        return f"worker_{self._worker_counter}"

    def invoke(self, task: str, recursion_limit: int = 5) -> SubagentResult:
        return asyncio.run(self._arun(task, recursion_limit))

    async def astream(self, task: str, recursion_limit: int = 5):
        """Async generator that yields events for TUI visibility."""
        result = None
        try:
            result = await self._arun(task, recursion_limit)
        except Exception as e:
            result = SubagentResult(task=task, output=str(e), step_count=0, total_tokens=0, error=str(e))

        for entry in (result.tool_log or []):
            yield "sub_tool_call", (entry["tool"], entry.get("args", {}))
            yield "sub_tool_result", (entry["tool"], entry.get("result", "(done)"))
        yield "sub_done", result

    async def _arun(self, task: str, recursion_limit: int = 5) -> SubagentResult:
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
        step_count = 0
        total_tokens = 0
        input_tokens = 0
        output_tokens = 0
        cost = 0.0
        tool_log = []
        worker_id = self._spawn(task, list(self.tool_executor._tools.keys())) if self.event_sink else ""
        llm_retries = 3

        for _ in range(recursion_limit):
            step_count += 1
            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)

            # LLM call with retry and exponential backoff
            response = None
            for retry in range(1 + llm_retries):
                t0 = time.perf_counter()
                llm_with_tools = self.llm.bind_tools(self.tool_executor._tools.values())
                try:
                    accumulated = ""
                    _tc_buffers: dict = {}
                    async for chunk in llm_with_tools.astream(messages):
                        if chunk.content:
                            accumulated += chunk.content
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
                    um = getattr(self.llm, "_last_usage", {})
                    if um:
                        response.usage_metadata = {
                            "input_tokens": um.get("prompt_tokens", 0),
                            "output_tokens": um.get("completion_tokens", 0),
                            "total_tokens": um.get("total_tokens", 0),
                        }
                except Exception as e:
                    if retry < llm_retries:
                        wait = (1.0 * (2 ** retry)) + random.uniform(0, 0.5)
                        time.sleep(wait)
                        continue
                    return SubagentResult(
                        task=task, output=f"LLM error after {llm_retries + 1} retries: {e}",
                        step_count=step_count, total_tokens=total_tokens,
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
                            time.sleep(wait)
                            continue
                        return SubagentResult(
                            task=task, output=(response.content or "")[:50000],
                            step_count=step_count, total_tokens=total_tokens,
                            cost=cost, tool_log=tool_log, thread_id=worker_id,
                            error=f"llm_api_error: {(response.content or '')[:200]}",
                        )
                break

            messages.append(response)
            elapsed = (time.perf_counter() - t0) * 1000

            um = getattr(response, "usage_metadata", None) or {}
            if um:
                total_tokens += um.get("total_tokens", 0)
                input_tokens += um.get("input_tokens", 0)
                output_tokens += um.get("output_tokens", 0)
            lu = getattr(self.llm, "_last_usage", {})
            if lu and lu.get("cost"):
                cost += lu.get("cost_details", {}).get("upstream_inference_cost", 0)

            # Record llm_response
            if self.event_sink:
                tc = []
                if getattr(response, "tool_calls", None):
                    for t in response.tool_calls:
                        tc.append({"name": t["name"], "args": t.get("args", {}), "id": t.get("id", "")})
                self.event_sink(worker_id, {
                    "type": "llm_response", "content": getattr(response, "content", ""),
                    "tool_calls": tc, "usage": um or {},
                    "duration_ms": elapsed,
                })

            if not getattr(response, "tool_calls", None):
                content = response.content if hasattr(response, "content") else str(response)
                result = SubagentResult(
                    task=task, output=content,
                    step_count=step_count, total_tokens=total_tokens,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                    cost=cost, tool_log=tool_log, thread_id=worker_id,
                )
                if self.event_sink:
                    self.event_sink(worker_id, {
                        "type": "agent_done", "steps": step_count,
                        "tool_calls": len(tool_log),
                    })
                return result

            for tc in response.tool_calls:
                tname = tc["name"]
                targs = tc.get("args", {})
                tc_result = self.tool_executor.execute(
                    type("ToolCall", (), {"name": tname, "args": targs, "id": tc.get("id", "")})()
                )
                tool_log.append({"tool": tname, "args": targs, "result": tc_result})
                messages.append(ToolMessage(content=tc_result, tool_call_id=tc.get("id", ""), name=tname))

                if self.event_sink:
                    self.event_sink(worker_id, {
                        "type": "tool_result", "content": tc_result,
                        "tool": tname, "tool_call_id": tc.get("id", ""),
                        "success": not tc_result.startswith("Error"),
                    })

        result = SubagentResult(
            task=task, output="(reached recursion limit)", step_count=step_count,
            total_tokens=total_tokens, cost=cost, tool_log=tool_log,
            error="recursion_limit_exceeded", thread_id=worker_id,
        )
        if self.event_sink:
            self.event_sink(worker_id, {"type": "agent_done", "steps": step_count, "errors": ["recursion_limit"]})
        return result


def make_task_tool(subagent_runtime: SubagentRuntime):
    """Create a sync `task` tool for event stream registration."""

    @tool
    def task(prompt: str) -> str:
        """Delegate a complex subtask to a sub-agent."""
        result = subagent_runtime.invoke(prompt)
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
        lines.append(f"  <usage steps=\"{result.step_count}\" tokens=\"{result.total_tokens}\" cost=\"{result.cost:.6f}\"/>")
        lines.append(f"</task>")
        return "\n".join(lines)

    return task
