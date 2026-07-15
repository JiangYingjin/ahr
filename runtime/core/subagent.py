"""子 Agent — 委托 Agent 执行的轻量包装。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

from runtime.core.agent import Agent, AgentConfig, AgentResult
from runtime.core.types import tool
from runtime.events.protocol import WorkerEventSink

# 向后兼容别名
SubagentResult = AgentResult


class SubagentRuntime:
    """子 Agent 运行时 — 包装 Agent，复用完整 ReAct 循环。

    与 Agent 共享完全相同的流式产出、tool prefetch、上下文管理、
    指数退避重试能力。event_sink 用于将子 Agent 事件写入父 JSONL。
    """

    SUBAGENT_SYSTEM_PROMPT = (
        "You are a sub-agent collaborating with other agents. "
        "Write your findings to the shared workspace so other agents can read them. "
        "Shared workspace: ~/.local/share/ahr/workspace/wall/  "
        "(use write_file to write, read_file to read). "
        "Other agents' outputs are written as .md files in that directory."
    )

    def __init__(self, llm, tools: list, context_manager=None,
                 hooks=None, event_sink: Optional[Callable] = None):
        self.llm = llm
        self.event_sink = event_sink
        self._worker_counter = 0
        self._worker_lock = threading.Lock()
        self._agent = Agent(AgentConfig(
            llm=llm, tools=tools,
            context=context_manager, hooks=hooks,
            system_prompt=self.SUBAGENT_SYSTEM_PROMPT,
        ))

    def _spawn(self, task: str, tools: list) -> str:
        with self._worker_lock:
            self._worker_counter += 1
            worker_id = f"worker_{self._worker_counter}"
        if self.event_sink:
            self.event_sink(worker_id, {
                "type": "session_init", "system_prompt": task, "tools": tools,
            })
        return worker_id

    async def ainvoke(self, task: str, recursion_limit: int = 5) -> AgentResult:
        worker_id = self._spawn(task, list(self._agent.tools))
        if self.event_sink:
            self._agent._event_sink = WorkerEventSink(self.event_sink, worker_id)
        r = await self._agent.ainvoke(task, worker_id, recursion_limit)
        r.task = task
        r.thread_id = worker_id
        return r

    async def astream(self, task: str, recursion_limit: int = 5):
        worker_id = self._spawn(task, list(self._agent.tools))
        if self.event_sink:
            self._agent._event_sink = WorkerEventSink(self.event_sink, worker_id)
        async for event_type, data in self._agent.astream_events(task, worker_id, recursion_limit):
            if event_type in ("agent_done", "done"):
                state = data[1] if event_type == "agent_done" else data
                yield "sub_done", AgentResult(
                    task=task, thread_id=worker_id,
                    output=state.get("output", ""),
                    llm_calls=state.get("llm_calls", 0),
                    total_tokens=state.get("total_tokens", 0),
                    tool_results=state.get("tool_results", []),
                )
                break


def make_task_tool(subagent_runtime: SubagentRuntime):
    @tool
    async def task(prompt: str) -> str:
        """委派复杂子任务给子 Agent 执行。"""
        result = await subagent_runtime.ainvoke(prompt)
        lines = [f"<task state=\"{'completed' if not result.errors else 'failed'}\">"]
        lines.append(f"  <task_result>")
        lines.append(f"  {result.output}")
        lines.append(f"  </task_result>")
        if result.tool_results:
            lines.append(f"  <log>")
            for entry in result.tool_results:
                args_str = str(entry.get("args", {}))
                if len(args_str) > 80:
                    args_str = args_str[:80] + "..."
                lines.append(f"    → {entry['tool']}({args_str})")
            lines.append(f"  </log>")
        lines.append(f"</task>")
        return "\n".join(lines)
    return task
