"""委派执行工具：创建子 Agent 执行复杂子任务。"""
from __future__ import annotations

import threading
from typing import Any, Callable

from runtime.core.agent import Agent
from runtime.core.llm import LLMProtocol
from runtime.core.types import tool, ToolInfo
from runtime.context import ContextManager
from runtime.toolkit import HookPipeline
from runtime.events.protocol import WorkerEventSink, NullEventSink

SUBAGENT_SYSTEM_PROMPT: str = (
    "You are a sub-agent collaborating with other agents. "
    "Write your findings to the shared workspace so other agents can read them. "
    "Shared workspace: ~/.local/share/ahr/workspace/wall/  "
    "(use write_file to write, read_file to read). "
    "Other agents' outputs are written as .md files in that directory."
)

_worker_counter: int = 0
_worker_lock: threading.Lock = threading.Lock()
_event_sink: Callable[[str, dict[str, Any]], Any] | None = None


def set_event_sink(sink: Callable[[str, dict[str, Any]], Any] | None) -> None:
    """设置运行时事件记录器。由 runner.py 在运行前调用。"""
    global _event_sink
    _event_sink = sink


def make_task_tool(
    llm: LLMProtocol,
    tools: list,
    hooks: HookPipeline | None = None,
    context_manager: ContextManager | None = None,
    event_sink: Callable[[str, dict[str, Any]], Any] | None = None,
) -> ToolInfo:
    """创建 task 工具。子 Agent 通过 recorded_invoke(quiet=True) 记录事件。"""
    @tool
    async def task(prompt: str) -> str:
        """Delegate a sub-task to a sub-agent.

        Args:
            prompt: Detailed description of the sub-task.
        """
        global _worker_counter
        with _worker_lock:
            _worker_counter += 1
            worker_id: str = f"worker_{_worker_counter}"

        sink: Callable[[str, dict[str, Any]], Any] | None = event_sink or _event_sink
        if sink:
            sink("session_init", {
                "type": "session_init", "thread_id": worker_id,
                "system_prompt": prompt, "tools": [getattr(t, "name", str(t)) for t in tools],
            })

        sub: Agent = Agent(
            llm=llm, tools=tools,
            hooks=hooks, context=context_manager,
            system_prompt=SUBAGENT_SYSTEM_PROMPT,
        )
        ws: WorkerEventSink | None = WorkerEventSink(sink, worker_id) if sink else None
        _, meta = await sub.recorded_invoke(prompt, sink=ws or NullEventSink(), thread_id=worker_id, quiet=True)

        lines: list[str] = [f"<task state=\"{'completed' if not meta.get('errors') else 'failed'}\">"]
        lines.append(f"  <task_result>")
        lines.append(f"  {meta.get('last_output', '')}")
        lines.append(f"  </task_result>")
        if meta.get("tool_calls", 0) > 0:
            lines.append(f"  <log>")
        lines.append(f"</task>")
        return "\n".join(lines)
    return task
