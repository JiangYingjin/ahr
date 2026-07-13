"""上下文管理器 — 委托给适当的策略实现，提供智能默认值。"""

from typing import Any, Optional
from harness.core.types import BaseMessage

from harness.context.budget import TokenBudget, BudgetConfig
from harness.context.window import SlidingWindow, SummarizeWindow, DropToolOutputWindow


class ContextManager:
    """上下文管理器：使用滑动窗口/摘要/丢弃工具输出等策略管理上下文窗口。"""

    def __init__(
        self,
        max_tokens: int = 128_000,
        strategy: str = "sliding_window",
        keep_last: int = 30,
        llm: Any = None,
    ):
        self.max_tokens = max_tokens
        self.strategy = strategy
        self.budget = TokenBudget(BudgetConfig(max_tokens=max_tokens))
        self._sliding = SlidingWindow(keep_last=keep_last)
        self._summarize = SummarizeWindow(llm=llm) if llm else None
        self._drop_tool = DropToolOutputWindow()

    def schedule_summarize(self, messages: list[BaseMessage]):
        """安排异步摘要（如果策略为 summarize_old）。"""
        if self._summarize and self.strategy == "summarize_old":
            self._summarize.schedule(messages)

    def trim_messages(
        self,
        messages: list[BaseMessage],
        strategy: Optional[str] = None,
    ) -> list[BaseMessage]:
        """根据策略裁剪消息列表以控制上下文窗口。"""
        strat = strategy or self.strategy

        if strat == "sliding_window":
            return self._sliding.apply(messages)
        elif strat == "summarize_old":
            if self._summarize:
                return self._summarize.apply(messages)
            return self._sliding.apply(messages)
        elif strat == "drop_tool_output":
            return self._drop_tool.apply(messages)

        return messages

    def estimate_tokens(self, messages: list[BaseMessage]) -> int:
        """估算消息列表的 token 总数。"""
        return self.budget.count(messages)

    def should_trim(self, messages: list[BaseMessage]) -> bool:
        """判断是否需要裁剪上下文。"""
        return self.budget.should_trim(messages)

    def truncate_tool_output(self, text: str) -> str:
        """截断工具输出至最大允许长度。"""
        return self.budget.truncate_tool_output(text)
