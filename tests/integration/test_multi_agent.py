"""Multi-agent: SubagentRuntime delegation — minimal unique behaviors."""

from runtime.core.subagent import SubagentRuntime, make_task_tool
from runtime.events.checkpoint import MockChatModel
from runtime.toolkit import ToolExecutor, ToolCall
from tests.unit._tools import echo


def test_subagent_returns_output():
    import asyncio
    rt = SubagentRuntime(llm=MockChatModel([{"content": "done", "tool_calls": []}]), tools=[echo])
    r = asyncio.run(rt.ainvoke("do"))
    assert r.error is None and "done" in r.output


def test_subagent_with_tool_call():
    import asyncio
    rt = SubagentRuntime(llm=MockChatModel([
        {"content": "", "tool_calls": [{"name": "echo", "args": {"text": "hi"}, "id": "c1"}]},
        {"content": "tool executed", "tool_calls": []},
    ]), tools=[echo])
    r = asyncio.run(rt.ainvoke("say hi"))
    assert r.error is None and len(r.tool_log) == 1


def test_task_tool_integration():
    import asyncio
    rt = SubagentRuntime(llm=MockChatModel([{"content": "sub done", "tool_calls": []}]), tools=[echo])
    task_tool = make_task_tool(rt)
    r = asyncio.run(ToolExecutor([task_tool]).aexecute(ToolCall(name="task", args={"prompt": "work"}, id="t1")))
    assert "sub done" in r
