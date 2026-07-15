"""委派执行工具：创建子 Agent 执行复杂子任务。"""

from __future__ import annotations

import contextvars
import threading
from typing import Any, Callable

from runtime.core.agent import Agent, AgentConfig
from runtime.core.types import tool, ToolInfo

SUBAGENT_SYSTEM_PROMPT: str = (
    "You are a sub-agent collaborating with other agents. "
    "Write your findings to the shared workspace so other agents can read them. "
    "Shared workspace: ~/.local/share/ahr/workspace/wall/  "
    "(use write_file to write, read_file to read). "
    "Other agents' outputs are written as .md files in that directory."
)

_worker_counter: int = 0
_worker_lock: threading.Lock = threading.Lock()
_task_event_sink: contextvars.ContextVar[Callable[[str, dict[str, Any]], Any] | None] = (
    contextvars.ContextVar("task_event_sink", default=None)
)


def set_event_sink(sink: Callable[[str, dict[str, Any]], Any] | None) -> None:
    """设置运行时事件记录器。由 runner.py 在运行前调用。"""
    _task_event_sink.set(sink)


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
        event_sink: 父事件记录器回调 (worker_id, dict) → None（优先于 contextvar）。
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

        sink: Callable[[str, dict[str, Any]], Any] | None = event_sink or _task_event_sink.get()
        if sink:
            sink("session_init", {
                "type": "session_init", "thread_id": worker_id,
                "system_prompt": prompt, "tools": [getattr(t, "name", str(t)) for t in tools],
            })
        sub: Agent = Agent(AgentConfig(
            llm=llm, tools=tools,
            hooks=hooks, context=context_manager,
            system_prompt=SUBAGENT_SYSTEM_PROMPT,
        ))
        output: str = ""
        tool_results: list[dict[str, Any]] = []
        errors: list[str] = []
        async for event_type, data in sub.astream_events(prompt, thread_id=worker_id):
            if event_type == "token":
                if not isinstance(data, tuple):
                    continue
                _, accumulated = data
                output = accumulated
            elif event_type == "llm_response":
                d: dict[str, Any] = data
                if sink:
                    sink("llm_response", {**d, "type": "llm_response", "thread_id": worker_id})
            elif event_type == "tool_result":
                name: str = data[0]
                content: str = data[1]
                call_id: str = data[2] if len(data) >= 3 else ""
                dur: float = data[3] if len(data) >= 4 else 0.0
                tool_results.append({"tool": name, "args": {}, "content": content[:2000]})
                if sink:
                    sink("tool_result", {"type": "tool_result", "thread_id": worker_id, "tool": name, "content": content, "tool_call_id": call_id, "success": not content.startswith("Error"), "duration_ms": dur})
            elif event_type == "agent_done":
                _, state = data
                errors = state.get("errors", [])
                lu: dict = state.get("_usage", {})
                if sink:
                    sink("agent_done", {"type": "agent_done", "thread_id": worker_id,
                        "events": state.get("llm_calls", 0),
                        "tool_calls": len(tool_results),
                        "total_tokens": state.get("total_tokens", 0),
                        "prompt_tokens": lu.get("prompt_tokens", 0) if lu else 0,
                        "completion_tokens": lu.get("completion_tokens", 0) if lu else 0,
                        "input_tokens": lu.get("input_tokens", 0) if lu else 0,
                        "cost": lu.get("cost_details", {}).get("upstream_inference_cost", 0) if lu else 0,
                        "total_duration_ms": lu.get("total_duration_ms", 0.0) if lu else 0.0,
                    })
                break
            elif event_type == "done":
                break

        lines: list[str] = [f"<task state=\"{'completed' if not errors else 'failed'}\">"]
        lines.append(f"  <task_result>")
        lines.append(f"  {output}")
        lines.append(f"  </task_result>")
        if tool_results:
            lines.append(f"  <log>")
            for entry in tool_results:
                args_str: str = str(entry.get("args", {}))
                if len(args_str) > 80:
                    args_str = args_str[:80] + "..."
                lines.append(f"    → {entry['tool']}({args_str})")
            lines.append(f"  </log>")
        lines.append(f"</task>")
        return "\n".join(lines)
    return task
