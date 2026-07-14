"""Multi-agent: SubagentRuntime delegation — minimal unique behaviors."""

from harness.core.subagent import SubagentRuntime, make_task_tool
from harness.events.checkpoint import MockChatModel
from harness.toolkit import ToolExecutor, ToolCall
from tests.unit._tools import echo


def test_subagent_returns_output():
    rt = SubagentRuntime(llm=MockChatModel([{"content": "done", "tool_calls": []}]), tools=[echo])
    r = rt.invoke("do")
    assert r.error is None and "done" in r.output


def test_subagent_with_tool_call():
    rt = SubagentRuntime(llm=MockChatModel([
        {"content": "", "tool_calls": [{"name": "echo", "args": {"text": "hi"}, "id": "c1"}]},
        {"content": "tool executed", "tool_calls": []},
    ]), tools=[echo])
    r = rt.invoke("say hi")
    assert r.error is None and len(r.tool_log) == 1


def test_task_tool_integration():
    rt = SubagentRuntime(llm=MockChatModel([{"content": "sub done", "tool_calls": []}]), tools=[echo])
    task_tool = make_task_tool(rt)
    r = ToolExecutor([task_tool]).execute(ToolCall(name="task", args={"prompt": "work"}, id="t1"))
    assert "sub done" in r
