"""Tests for Context Engineering — token budget, sliding window, summarization."""

import pytest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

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
        msgs = [HumanMessage(content=str(i)) for i in range(15)]
        trimmed = cm.trim_messages(msgs)
        assert len(trimmed) == 10

    def test_summarize_short(self):
        cm = ContextManager()
        msgs = [HumanMessage(content="a"), HumanMessage(content="b")]
        trimmed = cm.trim_messages(msgs, strategy="summarize_old")
        assert len(trimmed) == 2

    def test_summarize_long(self):
        cm = ContextManager()
        msgs = [HumanMessage(content=str(i)) for i in range(10)]
        trimmed = cm.trim_messages(msgs, strategy="summarize_old")
        assert len(trimmed) == 4  # system(0) + summary + last 2 = 4

    def test_estimate_tokens(self):
        cm = ContextManager()
        msgs = [HumanMessage(content="hello world")]
        est = cm.estimate_tokens(msgs)
        assert est > 0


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
        assert "9" in result[-1].content  # last message kept


class TestSummarizeWindow:
    def test_summarize(self):
        sw = SummarizeWindow(summarize_after=4)
        msgs = [SystemMessage(content="sys"), HumanMessage(content="a"), HumanMessage(content="b"), HumanMessage(content="c"), HumanMessage(content="d")]
        result = sw.apply(msgs)
        assert len(result) <= 5  # system + summary + last 3


class TestDropToolOutputWindow:
    def test_keep_recent_tools(self):
        dw = DropToolOutputWindow(keep_last_tool_results=2)
        msgs = []
        for i in range(5):
            msgs.append(AIMessage(content=f"thought {i}"))
            msgs.append(type("ToolMsg", (), {"type": "tool", "content": f"result {i}"})())
        result = dw.apply(msgs)
        tool_count = sum(1 for m in result if m.type == "tool")
        assert tool_count <= 2
