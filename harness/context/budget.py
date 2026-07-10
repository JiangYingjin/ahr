from dataclasses import dataclass
from typing import Optional

from langchain_core.messages import BaseMessage


@dataclass
class BudgetConfig:
    max_tokens: int = 128_000
    reserve_response: int = 4_000
    max_tool_output: int = 2_000
    system_prompt_tokens: int = 500


class TokenBudget:
    def __init__(self, config: Optional[BudgetConfig] = None):
        self.config = config or BudgetConfig()

    def remaining(self, messages: list[BaseMessage]) -> int:
        used = self._count(messages)
        return self.config.max_tokens - used - self.config.reserve_response

    def within_budget(self, messages: list[BaseMessage]) -> bool:
        return self.remaining(messages) > 0

    def should_trim(self, messages: list[BaseMessage]) -> bool:
        return self.remaining(messages) < self.config.max_tokens * 0.2

    def truncate_tool_output(self, text: str) -> str:
        if len(text) > self.config.max_tool_output:
            return text[: self.config.max_tool_output] + "\n...[truncated]"
        return text

    def count(self, messages: list[BaseMessage]) -> int:
        total = self.config.system_prompt_tokens
        for m in messages:
            content = m.content if isinstance(m.content, str) else str(m.content)
            total += len(content) // 2 + 50
        return total

    def _count(self, messages: list[BaseMessage]) -> int:
        return self.count(messages)
