"""Context Manager — delegates to proper strategy implementations with smart defaults."""

from typing import Optional
from langchain_core.messages import BaseMessage
from langchain_core.language_models import BaseChatModel

from harness.context.budget import TokenBudget, BudgetConfig
from harness.context.window import SlidingWindow, SummarizeWindow, DropToolOutputWindow


class ContextManager:
    def __init__(
        self,
        max_tokens: int = 128_000,
        strategy: str = "sliding_window",
        keep_last: int = 30,
        llm: Optional[BaseChatModel] = None,
    ):
        self.max_tokens = max_tokens
        self.strategy = strategy
        self.budget = TokenBudget(BudgetConfig(max_tokens=max_tokens))
        self._sliding = SlidingWindow(keep_last=keep_last)
        self._summarize = SummarizeWindow(llm=llm) if llm else None
        self._drop_tool = DropToolOutputWindow()

    def schedule_summarize(self, messages: list[BaseMessage]):
        if self._summarize and self.strategy == "summarize_old":
            self._summarize.schedule(messages)

    def trim_messages(
        self,
        messages: list[BaseMessage],
        strategy: Optional[str] = None,
    ) -> list[BaseMessage]:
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
        return self.budget.count(messages)

    def should_trim(self, messages: list[BaseMessage]) -> bool:
        return self.budget.should_trim(messages)

    def truncate_tool_output(self, text: str) -> str:
        return self.budget.truncate_tool_output(text)
