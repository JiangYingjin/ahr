"""Multi-agent: Agent reuse for sub-agent delegation."""
from runtime.core.agent import Agent, AgentConfig
from runtime.tools.builtin.task import make_task_tool
from runtime.events.checkpoint import MockLLMClient
from runtime.core.executor import ToolExecutor, ToolCall
from tests.unit._tools import echo


def test_direct_agent_as_subagent():
    import asyncio
    agent = Agent(AgentConfig(
        llm=MockLLMClient([{"content": "done", "tool_calls": []}]),
        tools=[echo],
    ))
    r = asyncio.run(agent.ainvoke("do"))
    assert not r.errors and "done" in r.output


def test_direct_agent_with_tool_call():
    import asyncio
    agent = Agent(AgentConfig(
        llm=MockLLMClient([
            {"content": "", "tool_calls": [{"name": "echo", "args": {"text": "hi"}, "id": "c1"}]},
            {"content": "tool executed", "tool_calls": []},
        ]),
        tools=[echo],
    ))
    r = asyncio.run(agent.ainvoke("say hi"))
    assert not r.errors and len(r.tool_results) == 1


def test_task_tool_integration():
    import asyncio
    llm = MockLLMClient([{"content": "sub done", "tool_calls": []}])
    task_tool = make_task_tool(llm, [echo])
    r = asyncio.run(ToolExecutor([task_tool]).aexecute(ToolCall(name="task", args={"prompt": "work"}, id="t1")))
    assert "sub done" in r
