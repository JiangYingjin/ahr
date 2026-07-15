"""委派执行工具：创建子 Agent 执行复杂子任务。"""

from __future__ import annotations

import threading
from typing import Any, Callable

from runtime.core.agent import Agent, AgentConfig, AgentResult
from runtime.core.types import tool, ToolInfo
from runtime.events.protocol import WorkerEventSink

SUBAGENT_SYSTEM_PROMPT: str = (
    "You are a sub-agent collaborating with other agents. "
    "Write your findings to the shared workspace so other agents can read them. "
    "Shared workspace: ~/.local/share/ahr/workspace/wall/  "
    "(use write_file to write, read_file to read). "
    "Other agents' outputs are written as .md files in that directory."
)

_worker_counter: int = 0
_worker_lock: threading.Lock = threading.Lock()


def make_task_tool(
    llm: Any,
    tools: list[Any],
    hooks: Any | None = None,
    context_manager: Any | None = None,
    event_sink: Callable[[str, dict[str, Any]], Any] | None = None,
) -> ToolInfo:
    """创建 task 工具。

    每次调用创建独立子 Agent 实例执行委派任务，返回格式化的 XML 结果。
    子 Agent 共享主 Agent 的 LLM、工具和钩子，但使用独立的提示词和线程 ID。

    Args:
        llm: 共享的 ChatModel 实例。
        tools: 工具列表（不含 task 自身）。
        hooks: HookPipeline 实例。
        context_manager: ContextManager 实例。
        event_sink: 父事件记录器回调 (worker_id, dict) → None。
    """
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

        sub: Agent = Agent(AgentConfig(
            llm=llm, tools=tools,
            hooks=hooks, context=context_manager,
            system_prompt=SUBAGENT_SYSTEM_PROMPT,
            event_sink=WorkerEventSink(event_sink, worker_id) if event_sink else None,
        ))
        r: AgentResult = await sub.ainvoke(prompt, thread_id=worker_id)
        lines: list[str] = [f"<task state=\"{'completed' if not r.errors else 'failed'}\">"]
        lines.append(f"  <task_result>")
        lines.append(f"  {r.output}")
        lines.append(f"  </task_result>")
        if r.tool_results:
            lines.append(f"  <log>")
            for entry in r.tool_results:
                args_str: str = str(entry.get("args", {}))
                if len(args_str) > 80:
                    args_str = args_str[:80] + "..."
                lines.append(f"    → {entry['tool']}({args_str})")
            lines.append(f"  </log>")
        lines.append(f"</task>")
        return "\n".join(lines)
    return task
