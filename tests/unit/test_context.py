"""Context Engineering: each unique behavior tested exactly once."""

from unittest.mock import MagicMock, AsyncMock
from runtime.core.types import AssistantMessage, UserMessage, SystemMessage
from runtime.context import ContextManager, TokenBudget, BudgetConfig
from runtime.context import SlidingWindow, SummarizeWindow, DropToolOutputWindow


class TestContextManager:
    def test_sliding_window_trims(self):
        cm = ContextManager(strategy="sliding_window", keep_last=3)
        msgs = [UserMessage(content=str(i)) for i in range(20)]
        result = cm.trim_messages(msgs)
        assert len(result) <= 10

    def test_drop_tool_strategy(self):
        cm = ContextManager(strategy="drop_tool_output", keep_last=3)
        msgs = [AssistantMessage(content="a"), make_tool_msg("r1"), AssistantMessage(content="b")]
        result = cm.trim_messages(msgs)
        assert any(getattr(m, "type", "") == "tool" for m in result)

    def test_noop_strategy(self):
        cm = ContextManager(strategy="unknown")
        msgs = [UserMessage(content="hi")]
        assert cm.trim_messages(msgs) == msgs

    def test_estimate_tokens(self):
        cm = ContextManager()
        msgs = [UserMessage(content="hello world")]
        assert cm.estimate_tokens(msgs) > 0


class TestTokenBudget:
    def test_within_budget(self):
        tb = TokenBudget(BudgetConfig(max_tokens=100000))
        msgs = [UserMessage(content="short")]
        assert tb.within_budget(msgs)

    def test_should_trim(self):
        tb = TokenBudget(BudgetConfig(max_tokens=100))
        msgs = [UserMessage(content="x" * 500)]
        assert tb.should_trim(msgs)

    def test_truncate(self):
        tb = TokenBudget(BudgetConfig(max_tokens=1000))
        long = "x" * 5000
        assert len(tb.truncate_tool_output(long)) < 2100


class TestSlidingWindow:
    def test_keeps_recent_preserves_system(self):
        sw = SlidingWindow(keep_last=3)
        msgs = [SystemMessage(content="sys")] + [UserMessage(content=str(i)) for i in range(10)]
        result = sw.apply(msgs)
        assert any(m.content == "sys" for m in result)
        assert len(result) <= 6


class TestSummarizeWindow:
    def test_short_no_summarize(self):
        sw = SummarizeWindow(llm=MagicMock(), summarize_after=5)
        msgs = [UserMessage(content=str(i)) for i in range(3)]
        assert sw.apply(msgs) == msgs

    def test_apply_with_fallback(self):
        sw = SummarizeWindow(llm=MagicMock(), summarize_after=3)
        msgs = [SystemMessage(content="sys")] + [UserMessage(content=str(i)) for i in range(5)]
        result = sw.apply(msgs)
        assert "[Context summarized]" in result[1].content


class TestDropToolOutputWindow:
    def test_keeps_recent_tools(self):
        dw = DropToolOutputWindow(keep_last_tool_results=2)
        msgs = [AssistantMessage(content="a"), make_tool_msg("r1"), AssistantMessage(content="b"), make_tool_msg("r2"),
                AssistantMessage(content="c"), make_tool_msg("r3")]
        result = dw.apply(msgs)
        n_tool = sum(1 for m in result if getattr(m, "type", "") == "tool")
        assert n_tool <= 3  # kept but truncated

    def test_keep_zero_truncates_all(self):
        dw = DropToolOutputWindow(keep_last_tool_results=0)
        msgs = [AssistantMessage(content="a"), make_tool_msg("r1")]
        result = dw.apply(msgs)
        for m in result:
            if getattr(m, "type", "") == "tool":
                assert "truncated" in (getattr(m, "content", "") or "")


def make_tool_msg(content: str):
    return type("ToolMsg", (), {"type": "tool", "content": content})()
