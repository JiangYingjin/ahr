"""委派执行工具：创建子 Agent 执行复杂子任务。"""
from __future__ import annotations

import itertools
from typing import Any, Callable

from runtime.core.agent import Engine
from runtime.core.llm import LLMProtocol
from runtime.core.types import tool, ToolInfo
from runtime.context import ContextManager
from runtime.toolkit import HookPipeline
from runtime.events.protocol import WorkerEventSink, NullEventSink
from runtime.settings import settings


def _subagent_prompt() -> str:
    ws = str(settings.workspace)
    return (
        "You are a sub-agent collaborating with other agents. "
        "Write your findings to the shared workspace so other agents can read them. "
        f"Shared workspace: {ws}/wall/  "
        "(use write_file to write, read_file to read). "
        "Other agents' outputs are written as .md files in that directory."
    )


class _SinkHolder:
    """Mutable holder for lazy sink injection. Set by Engine.set_task_sink()."""
    def __init__(self) -> None:
        self.fn: Callable[[str, dict[str, Any]], Any] | None = None


def make_task_tool(
    llm: LLMProtocol,
    tools: list,
    hooks: HookPipeline | None = None,
    context_manager: ContextManager | None = None,
) -> ToolInfo:
    """创建 task 工具。通过 task._sink_holder 注入运行时事件记录器。"""
    holder = _SinkHolder()
    _worker_counter: itertools.count = itertools.count(1)

    @tool
    async def task(prompt: str) -> str:
        """Delegate a sub-task to a sub-agent.

        Args:
            prompt: Detailed description of the sub-task.
        """
        worker_id: str = f"worker_{next(_worker_counter)}"
        sink_fn = holder.fn

        if sink_fn:
            sink_fn("session_init", {
                "type": "session_init", "thread_id": worker_id,
                "system_prompt": prompt, "tools": [t.name for t in tools],
            })

        sub: Engine = Engine(
            llm=llm, tools=tools,
            hooks=hooks, context=context_manager,
            system_prompt=_subagent_prompt(),
        )
        ws: WorkerEventSink | None = WorkerEventSink(sink_fn, worker_id) if sink_fn else None
        _, meta = await sub.recorded_invoke(prompt, sink=ws or NullEventSink(), thread_id=worker_id, quiet=True)

        lines: list[str] = [f"<task state=\"{'completed' if not meta.get('errors') else 'failed'}\">"]
        lines.append("  <task_result>")
        lines.append(f"  {meta.get('last_output', '')}")
        lines.append("  </task_result>")
        tool_log: list = meta.get("tool_log", [])
        if tool_log:
            lines.append("  <log>")
            for entry in tool_log:
                name = entry.get("name", "?")
                args = entry.get("args", {})
                ok = entry.get("success", True)
                preview = entry.get("result_preview", "")
                status = "✅" if ok else "❌"
                lines.append(f"    [{entry.get('seq', '?')}] {status} {name}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
                if preview:
                    lines.append(f"      {preview}")
            lines.append("  </log>")
        lines.append("</task>")
        return "\n".join(lines)

    task._sink_holder = holder
    return task
