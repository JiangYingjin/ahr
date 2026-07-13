from dataclasses import dataclass
from typing import Optional

from harness.core.types import BaseMessage


@dataclass
class BudgetConfig:
    """预算配置：最大 token 数、预留响应空间、工具输出上限等。"""
    max_tokens: int = 128_000
    reserve_response: int = 4_000
    max_tool_output: int = 2_000
    system_prompt_tokens: int = 500


class TokenBudget:
    """Token 预算管理：计算已用、剩余、判断是否需要裁剪。"""

    def __init__(self, config: Optional[BudgetConfig] = None):
        self.config = config or BudgetConfig()

    def remaining(self, messages: list[BaseMessage]) -> int:
        """计算剩余可用 token 数。"""
        used = self._count(messages)
        return self.config.max_tokens - used - self.config.reserve_response

    def within_budget(self, messages: list[BaseMessage]) -> bool:
        """判断当前消息是否在预算范围内。"""
        return self.remaining(messages) > 0

    def should_trim(self, messages: list[BaseMessage]) -> bool:
        """判断是否需要裁剪上下文（剩余不足 20% 时触发）。"""
        return self.remaining(messages) < self.config.max_tokens * 0.2

    def truncate_tool_output(self, text: str) -> str:
        """截断工具输出至最大允许长度。"""
        if len(text) > self.config.max_tool_output:
            return text[: self.config.max_tool_output] + "\n...[truncated]"
        return text

    def count(self, messages: list[BaseMessage]) -> int:
        """估算消息列表的 token 总数。"""
        total = self.config.system_prompt_tokens
        for m in messages:
            content = m.content if isinstance(m.content, str) else str(m.content)
            total += len(content) // 2 + 50
        return total

    def _count(self, messages: list[BaseMessage]) -> int:
        """_count 的内部实现，委托给 count。"""
        return self.count(messages)
