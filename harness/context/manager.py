from typing import Optional
from langchain_core.messages import BaseMessage, HumanMessage


class ContextManager:
    def __init__(self, max_tokens: int = 128_000):
        self.max_tokens = max_tokens
        self.strategy = "sliding_window"

    def trim_messages(
        self,
        messages: list[BaseMessage],
        strategy: Optional[str] = None,
    ) -> list[BaseMessage]:
        strategy = strategy or self.strategy
        if strategy == "sliding_window":
            return self._sliding_window(messages)
        elif strategy == "summarize_old":
            return self._summarize_old(messages)
        return messages

    def _sliding_window(self, messages: list[BaseMessage], keep_last: int = 10) -> list[BaseMessage]:
        if len(messages) <= keep_last:
            return messages
        return messages[-keep_last:]

    def _summarize_old(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(messages) <= 3:
            return messages
        summary = f"[Previous {len(messages)-2} turns summarized]"
        return [messages[0], HumanMessage(content=summary)] + messages[-2:]

    def estimate_tokens(self, messages: list[BaseMessage]) -> int:
        total = 0
        for m in messages:
            content = m.content if isinstance(m.content, str) else str(m.content)
            total += len(content) // 2 + 50
        return total
