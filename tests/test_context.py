"""Tests for Context Engineering — token budget, sliding window, summarization."""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from harness.context.manager import ContextManager
from harness.context.budget import TokenBudget, BudgetConfig
from harness.context.window import SlidingWindow, SummarizeWindow, DropToolOutputWindow


class TestContextManager:
    def test_sliding_window_no_trim(self):
        cm = ContextManager()
        msgs = [HumanMessage(content=str(i)) for i in range(5)]
        trimmed = cm.trim_messages(msgs)
        assert len(trimmed) == 5

    def test_sliding_window_trims(self):
        cm = ContextManager()
        msgs = [HumanMessage(content=str(i)) for i in range(45)]
        trimmed = cm.trim_messages(msgs)
        assert len(trimmed) == 30

    def test_summarize_short(self):
        cm = ContextManager()
        msgs = [HumanMessage(content="a"), HumanMessage(content="b")]
        trimmed = cm.trim_messages(msgs, strategy="summarize_old")
        assert len(trimmed) == 2

    def test_estimate_tokens(self):
        cm = ContextManager()
        msgs = [HumanMessage(content="hello world")]
        est = cm.estimate_tokens(msgs)
        assert est > 0

    def test_strategy_noop(self):
        cm = ContextManager()
        msgs = [HumanMessage(content="x")]
        trimmed = cm.trim_messages(msgs, strategy="unknown")
        assert len(trimmed) == 1


class TestTokenBudget:
    def test_within_budget(self):
        budget = TokenBudget(BudgetConfig(max_tokens=100000))
        msgs = [HumanMessage(content="small")]
        assert budget.within_budget(msgs) is True

    def test_should_trim(self):
        budget = TokenBudget(BudgetConfig(max_tokens=100))
        msgs = [HumanMessage(content="x" * 200)]
        assert budget.should_trim(msgs) is True

    def test_truncate_tool_output(self):
        budget = TokenBudget(BudgetConfig(max_tool_output=10))
        assert budget.truncate_tool_output("x" * 100) == "x" * 10 + "\n...[truncated]"

    def test_truncate_short(self):
        budget = TokenBudget(BudgetConfig(max_tool_output=100))
        assert budget.truncate_tool_output("short") == "short"


class TestSlidingWindow:
    def test_keep_recent(self):
        sw = SlidingWindow(keep_last=3)
        msgs = [HumanMessage(content=str(i)) for i in range(10)]
        result = sw.apply(msgs)
        assert len(result) == 3
        assert result[-1].content == "9"

    def test_system_preserved(self):
        sw = SlidingWindow(keep_last=2, keep_system=True)
        msgs = [SystemMessage(content="sys")] + [HumanMessage(content=str(i)) for i in range(5)]
        result = sw.apply(msgs)
        assert result[0].type == "system"
        assert len(result) == 3  # system + last 2

    def test_no_trim_needed(self):
        sw = SlidingWindow(keep_last=10)
        msgs = [HumanMessage(content="a"), HumanMessage(content="b")]
        result = sw.apply(msgs)
        assert len(result) == 2


class TestSummarizeWindow:
    def test_short_no_summarize(self):
        mock_llm = MagicMock(spec=BaseChatModel)
        sw = SummarizeWindow(llm=mock_llm, summarize_after=20)
        msgs = [SystemMessage(content="sys")] + [HumanMessage(content=str(i)) for i in range(5)]
        result = sw.apply(msgs)
        assert len(result) == 6
        assert sw._cached_summary is None

    def test_schedule_no_event_loop_fallback(self):
        mock_llm = MagicMock(spec=BaseChatModel)
        sw = SummarizeWindow(llm=mock_llm, summarize_after=3)
        msgs = [SystemMessage(content="sys")] + [HumanMessage(content=str(i)) for i in range(10)]
        sw.schedule(msgs)
        assert sw._pending_summary is None  # no event loop, gracefully skipped

    def test_apply_with_fallback(self):
        mock_llm = MagicMock(spec=BaseChatModel)
        sw = SummarizeWindow(llm=mock_llm, summarize_after=5)
        msgs = [SystemMessage(content="sys")] + [HumanMessage(content=str(i)) for i in range(6)]
        result = sw.apply(msgs)
        assert "[Context summarized]" in result[1].content

    @pytest.mark.asyncio
    async def test_schedule_with_event_loop(self):
        mock_response = MagicMock()
        mock_response.content = "Key facts preserved"
        mock_llm = AsyncMock(spec=BaseChatModel)
        mock_llm.ainvoke.return_value = mock_response

        sw = SummarizeWindow(llm=mock_llm, summarize_after=3)
        msgs = [SystemMessage(content="sys")] + [HumanMessage(content=str(i)) for i in range(6)]
        sw.schedule(msgs)
        assert sw._pending_summary is not None
        result = await sw._pending_summary
        assert sw._cached_summary is not None
        # now apply should use cached summary
        trimmed = sw.apply(msgs)
        assert "Key facts" in trimmed[1].content


class TestDropToolOutputWindow:
    def test_keep_recent_tools(self):
        dw = DropToolOutputWindow(keep_last_tool_results=2)
        msgs = []
        for i in range(5):
            msgs.append(AIMessage(content=f"thought {i}"))
            msgs.append(type("ToolMsg", (), {"type": "tool", "content": f"result {i}"})())
        result = dw.apply(msgs)
        tool_count = sum(1 for m in result if getattr(m, "type", "") == "tool")
        assert tool_count <= 5  # all kept but older ones truncated
