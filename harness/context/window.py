from typing import Optional
from langchain_core.messages import BaseMessage, HumanMessage


class SlidingWindow:
    def __init__(self, keep_last: int = 10, keep_system: bool = True):
        self.keep_last = keep_last
        self.keep_system = keep_system

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(messages) <= self.keep_last:
            return messages
        if self.keep_system:
            system = [m for m in messages if m.type == "system"]
            recent = messages[-self.keep_last :]
            return system + recent
        return messages[-self.keep_last :]


class SummarizeWindow:
    def __init__(self, summarize_after: int = 6):
        self.summarize_after = summarize_after

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(messages) <= self.summarize_after:
            return messages
        first = messages[0]
        n_old = len(messages) - self.summarize_after + 1
        summary = f"[Previous {n_old} turns summarized. Key context preserved.]"
        return [first, HumanMessage(content=summary)] + messages[-(self.summarize_after - 1) :]


class DropToolOutputWindow:
    def __init__(self, keep_last_tool_results: int = 2):
        self.keep_last_tool_results = keep_last_tool_results

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        result = []
        tool_count = 0
        for m in reversed(messages):
            if m.type == "tool":
                if tool_count < self.keep_last_tool_results:
                    result.append(m)
                    tool_count += 1
            else:
                result.append(m)
        result.reverse()
        return result
