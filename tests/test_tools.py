"""Tests for ToolExecutor — custom implementation replacing LangGraph's built-in ToolNode."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langchain_core.tools import tool

from harness.tools.executor import ToolExecutor, ToolCall


@tool
def echo(text: str) -> str:
    """Echo the input text."""
    return f"echo: {text}"


@tool
def failing_tool() -> str:
    """Always fails."""
    raise ValueError("intentional failure")


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@pytest.fixture
def executor():
    return ToolExecutor([echo, failing_tool, add])


class TestToolCall:
    def test_parse_calls_empty(self, executor):
        msg = AIMessage(content="no tools")
        assert executor.parse_calls(msg) == []

    def test_parse_calls_with_tools(self, executor):
        msg = AIMessage(
            content="using tools",
            tool_calls=[
                {"name": "echo", "args": {"text": "hello"}, "id": "call_1"},
                {"name": "add", "args": {"a": 1, "b": 2}, "id": "call_2"},
            ],
        )
        calls = executor.parse_calls(msg)
        assert len(calls) == 2
        assert calls[0].name == "echo"
        assert calls[0].args == {"text": "hello"}
        assert calls[1].name == "add"

    def test_parse_calls_human_message(self, executor):
        msg = HumanMessage(content="hi")
        assert executor.parse_calls(msg) == []


class TestToolExecutor:
    def test_execute_success(self, executor):
        call = ToolCall(name="echo", args={"text": "world"}, id="call_1")
        result = executor.execute(call)
        assert "echo: world" in result

    def test_execute_add(self, executor):
        call = ToolCall(name="add", args={"a": 3, "b": 4}, id="call_2")
        result = executor.execute(call)
        assert "7" in result

    def test_execute_not_found(self, executor):
        call = ToolCall(name="nonexistent", args={}, id="call_3")
        result = executor.execute(call)
        assert "not found" in result

    def test_execute_retry_on_failure(self, executor):
        call = ToolCall(name="failing_tool", args={}, id="call_4")
        result = executor.execute(call)
        assert "Error" in result
        assert "failed" in result

    def test_to_tool_messages(self, executor):
        msg = AIMessage(
            content="testing",
            tool_calls=[{"name": "echo", "args": {"text": "hi"}, "id": "call_5"}],
        )
        msgs = executor.to_tool_messages(msg)
        assert len(msgs) == 1
        assert isinstance(msgs[0], ToolMessage)
        assert "echo: hi" in msgs[0].content

    def test_to_tool_messages_empty(self, executor):
        msg = AIMessage(content="no tools")
        msgs = executor.to_tool_messages(msg)
        assert msgs == []

    def test_has_tool_calls_true(self, executor):
        msg = AIMessage(
            content="calling",
            tool_calls=[{"name": "echo", "args": {}, "id": "c1"}],
        )
        assert executor.has_tool_calls(msg) is True

    def test_has_tool_calls_false(self, executor):
        msg = AIMessage(content="no calls")
        assert executor.has_tool_calls(msg) is False

    def test_has_tool_calls_human_message(self, executor):
        assert executor.has_tool_calls(HumanMessage(content="hi")) is False
