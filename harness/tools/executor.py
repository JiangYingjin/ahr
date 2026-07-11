"""Custom Tool Executor — replaces LangGraph's built-in ToolNode.

Why custom: interviewers ask how ToolNode works internally.
This implementation shows understanding of:
   1. Parsing AIMessage.tool_calls
   2. Dispatching to registered tools
   3. Error handling with retry
   4. Returning ToolMessage with proper id tracking

Hooks: pre-execution HookPipeline for security/audit/rate-limit.
"""

import time
import traceback
from typing import Any, Optional

from harness.core.types import AIMessage, ToolMessage
from harness.tools.hooks import HookDecision, HookPipeline, HookResult


class ToolCall:
    def __init__(self, name: str, args: dict, id: str):
        self.name = name
        self.args = args
        self.id = id

    def __repr__(self):
        return f"ToolCall({self.name}, args={self.args})"


class ToolExecutor:
    def __init__(self, tools: list, max_retries: int = 2, hooks: Optional[HookPipeline] = None):
        self._tools = {t.name: t for t in tools}
        self.max_retries = max_retries
        self.hooks = hooks or HookPipeline()

    def parse_calls(self, message: AIMessage) -> list[ToolCall]:
        if not hasattr(message, "tool_calls") or not message.tool_calls:
            return []
        return [
            ToolCall(
                name=tc.get("name", ""),
                args=tc.get("args", {}),
                id=tc.get("id", f"call_{i}"),
            )
            for i, tc in enumerate(message.tool_calls)
        ]

    def execute(self, call: ToolCall) -> str:
        hook_result = self.hooks.run_before(call.name, call.args)
        if hook_result.decision == HookDecision.DENY:
            return f"[Denied] {hook_result.detail}"

        tool = self._tools.get(call.name)
        if not tool:
            error_msg = f"Tool '{call.name}' not found. Available: {list(self._tools.keys())}"
            return error_msg

        last_error = None
        for attempt in range(1 + self.max_retries):
            try:
                if attempt > 0:
                    wait = 0.5 * (2 ** (attempt - 1))
                    time.sleep(wait)
                result = tool.invoke(call.args)
                if isinstance(result, str):
                    return result
                return str(result)
            except Exception as e:
                last_error = f"Attempt {attempt + 1}/{1 + self.max_retries} failed: {e}\n{traceback.format_exc()[:500]}"

        return f"Error: {last_error}"

    def to_tool_messages(self, message: AIMessage) -> list[ToolMessage]:
        calls = self.parse_calls(message)
        messages = []
        for call in calls:
            content = self.execute(call)
            messages.append(ToolMessage(
                content=content,
                tool_call_id=call.id,
                name=call.name,
            ))
        return messages

    def has_tool_calls(self, message: Any) -> bool:
        return isinstance(message, AIMessage) and bool(
            getattr(message, "tool_calls", None)
        )
