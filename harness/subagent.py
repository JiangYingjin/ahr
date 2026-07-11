"""Sub-agent manager — spawns child AgentRuntime instances for delegated tasks.

References: KiloCode's task tool mechanism.
Supports both sync invoke (for regular tools) and async streaming (for TUI visibility).
"""

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from harness.llm import LiteChatModel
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


class SubagentRuntime:
    """Lightweight AgentRuntime for sub-agent execution."""

    def __init__(self, llm: LiteChatModel, tools: list, context_manager: Optional[ContextManager] = None):
        self.llm = llm
        self.tool_executor = ToolExecutor(tools)
        self.context_manager = context_manager

    def invoke(self, task: str, recursion_limit: int = 20) -> SubagentResult:
        return self._run(task, recursion_limit)

    async def astream(self, task: str, recursion_limit: int = 20):
        """Async generator that yields events for TUI visibility.

        Yields: (event_type, data)
          "sub_token"     → token_text
          "sub_tool_call" → (tool_name, args)
          "sub_tool_result" → (tool_name, content)
          "sub_done"      → SubagentResult
        """
        result = None
        try:
            result = self._run(task, recursion_limit, event_callback=None)
        except Exception as e:
            result = SubagentResult(task=task, output=str(e), step_count=0, total_tokens=0, error=str(e))

        # Yield the full log after sub-agent finishes
        for entry in (result.tool_log or []):
            yield "sub_tool_call", (entry["tool"], entry.get("args", {}))
            yield "sub_tool_result", (entry["tool"], entry.get("result", "(done)")[:2000])
        yield "sub_done", result

    def _run(self, task: str, recursion_limit: int = 20, event_callback=None) -> SubagentResult:
        from langchain_core.messages import ToolMessage
        messages = [HumanMessage(content=task)]
        step_count = 0
        total_tokens = 0
        input_tokens = 0
        output_tokens = 0
        cost = 0.0
        tool_log = []

        for _ in range(recursion_limit):
            step_count += 1
            if self.context_manager:
                messages = self.context_manager.trim_messages(messages)

            llm_with_tools = self.llm.bind_tools(self.tool_executor._tools.values())
            response = llm_with_tools.invoke(messages)
            messages.append(response)

            um = getattr(response, "usage_metadata", None) or {}
            if um:
                total_tokens += um.get("total_tokens", 0)
                input_tokens += um.get("input_tokens", 0)
                output_tokens += um.get("output_tokens", 0)
            lu = getattr(self.llm, "_last_usage", {})
            if lu and lu.get("cost"):
                cost += lu.get("cost_details", {}).get("upstream_inference_cost", 0)

            if not getattr(response, "tool_calls", None):
                content = response.content if hasattr(response, "content") else str(response)
                return SubagentResult(
                    task=task, output=content[:50000],
                    step_count=step_count, total_tokens=total_tokens,
                    input_tokens=input_tokens, output_tokens=output_tokens, cost=cost, tool_log=tool_log,
                )

            for tc in response.tool_calls:
                tname = tc["name"]
                targs = tc.get("args", {})
                tc_result = self.tool_executor.execute(type("ToolCall", (), {"name": tname, "args": targs, "id": tc.get("id", "")})())
                tool_log.append({"tool": tname, "args": targs, "result": tc_result[:500]})
                messages.append(ToolMessage(content=tc_result, tool_call_id=tc.get("id", ""), name=tname))

        return SubagentResult(
            task=task, output="(reached recursion limit)", step_count=step_count,
            total_tokens=total_tokens, cost=cost, tool_log=tool_log, error="recursion_limit_exceeded",
        )


def make_task_tool(subagent_runtime: SubagentRuntime):
    """Create a sync `task` tool for LangGraph registration. The real work
    happens in astream_tokens via SubagentRuntime.astream(), but the tool
    definition is needed for tool_call to be recognized and for fallback."""

    @tool
    def task(prompt: str) -> str:
        """Delegate a complex subtask to a sub-agent. Use for web search, file operations, data analysis — any task that can run independently."""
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
