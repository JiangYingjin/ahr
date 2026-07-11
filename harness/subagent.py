"""Sub-agent manager — spawns child AgentRuntime instances for delegated tasks.

References: KiloCode's task tool mechanism.
A sub-agent runs a complete Agent Loop (LLM + tools) in a fresh state,
returns structured results back to the parent.
"""

from dataclasses import dataclass, field
from typing import Any, Optional
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from harness.llm import LiteChatModel
from harness.tools.registry import ToolRegistry
from harness.tools.executor import ToolExecutor
from harness.context.manager import ContextManager
from harness.core.state import AgentState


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
    """A lightweight AgentRuntime for sub-agent execution."""

    def __init__(self, llm: LiteChatModel, tools: list, context_manager: Optional[ContextManager] = None):
        self.llm = llm
        self.tool_executor = ToolExecutor(tools)
        self.context_manager = context_manager

    def invoke(self, task: str, recursion_limit: int = 20) -> SubagentResult:
        from langchain_core.messages import AIMessage, BaseMessage
        messages: list[BaseMessage] = [HumanMessage(content=task)]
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
                    task=task,
                    output=content[:50000],
                    step_count=step_count,
                    total_tokens=total_tokens,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost=cost,
                    tool_log=tool_log,
                )

            for tc in response.tool_calls:
                tname = tc["name"]
                targs = tc.get("args", {})
                tool_log.append({"tool": tname, "args": targs})
                tool_call = type("ToolCall", (), {"name": tname, "args": targs, "id": tc.get("id", "")})()
                result = self.tool_executor.execute(tool_call)
                from langchain_core.messages import ToolMessage
                messages.append(ToolMessage(content=result, tool_call_id=tc.get("id", ""), name=tname))

        return SubagentResult(
            task=task,
            output="(reached recursion limit)",
            step_count=step_count,
            total_tokens=total_tokens,
            cost=cost,
            tool_log=tool_log,
            error="recursion_limit_exceeded",
        )


def make_task_tool(subagent_runtime: SubagentRuntime):
    """Create a `task` tool bound to a specific SubagentRuntime instance."""

    @tool
    def task(prompt: str) -> str:
        """Delegate a complex subtask to a sub-agent. Use for web search, file operations, data analysis — any task that can run independently. The sub-agent runs with a fresh context and returns structured results. You (the parent) stay focused on orchestrating and producing the final response."""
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
