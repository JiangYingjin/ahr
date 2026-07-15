"""task 工具 — 每次调用创建一个子 Agent 执行委派任务。"""
from __future__ import annotations

import threading

from runtime.core.agent import Agent, AgentConfig
from runtime.core.types import tool
from runtime.events.protocol import WorkerEventSink

SUBAGENT_SYSTEM_PROMPT = (
    "You are a sub-agent collaborating with other agents. "
    "Write your findings to the shared workspace so other agents can read them. "
    "Shared workspace: ~/.local/share/ahr/workspace/wall/  "
    "(use write_file to write, read_file to read). "
    "Other agents' outputs are written as .md files in that directory."
)

_worker_counter = 0
_worker_lock = threading.Lock()


def make_task_tool(llm, tools, hooks=None, context_manager=None, event_sink=None):
    """创建 `task` 工具。每次调用创建一个子 Agent，返回格式化的 XML 结果。"""
    @tool
    async def task(prompt: str) -> str:
        global _worker_counter
        with _worker_lock:
            _worker_counter += 1
            worker_id = f"worker_{_worker_counter}"

        sub = Agent(AgentConfig(
            llm=llm, tools=tools,
            hooks=hooks, context=context_manager,
            system_prompt=SUBAGENT_SYSTEM_PROMPT,
            event_sink=WorkerEventSink(event_sink, worker_id) if event_sink else None,
        ))
        r = await sub.ainvoke(prompt, thread_id=worker_id)
        lines = [f"<task state=\"{'completed' if not r.errors else 'failed'}\">"]
        lines.append(f"  <task_result>")
        lines.append(f"  {r.output}")
        lines.append(f"  </task_result>")
        if r.tool_results:
            lines.append(f"  <log>")
            for entry in r.tool_results:
                args_str = str(entry.get("args", {}))
                if len(args_str) > 80:
                    args_str = args_str[:80] + "..."
                lines.append(f"    → {entry['tool']}({args_str})")
            lines.append(f"  </log>")
        lines.append(f"</task>")
        return "\n".join(lines)
    return task
