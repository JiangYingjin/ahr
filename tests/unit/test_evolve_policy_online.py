"""Engine 探索策略接入：stop 动作注入收尾提示，默认不影响行为。"""

import asyncio

from runtime.core.agent import Engine
from runtime.core.types import AssistantMessageChunk, tool


@tool
def ping() -> str:
    return "pong"


class _Mock:
    _tools = None

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls: list[list[str]] = []

    def with_tools(self, t):
        self._tools = t
        return self

    async def astream(self, messages):
        self.calls.append([getattr(m, "content", "") for m in messages])
        if not self._replies:
            return
        for content, tcc in self._replies.pop(0):
            yield AssistantMessageChunk(content=content, tool_call_chunks=tcc)


class _StopPolicy:
    name = "stop_now"

    def __init__(self):
        self.states: list[dict] = []

    def decide(self, state):
        self.states.append(state)
        return "stop"


def _collect(agent: Engine, task: str, thread: str) -> list:
    events = []

    async def run():
        async for ev in agent.astream_events(task, thread, max_steps=5):
            events.append(ev)

    asyncio.run(run())
    return events


def test_policy_stop_injects_final_answer_prompt():
    mock = _Mock([
        [("", [{"id": "c1", "name": "ping", "args": "{}", "index": 0}])],
        [("done", [])],
    ])
    policy = _StopPolicy()
    agent = Engine(tools=[ping], llm=mock, policy=policy)
    events = _collect(agent, "ping it", "policy_stop")

    assert policy.states and policy.states[0]["step"] == 1
    assert any("EXPLORATION BUDGET POLICY" in c for c in mock.calls[1])
    assert any(ev.type == "turn_done" for ev in events)


def test_no_policy_behavior_unchanged():
    mock = _Mock([
        [("", [{"id": "c1", "name": "ping", "args": "{}", "index": 0}])],
        [("done", [])],
    ])
    agent = Engine(tools=[ping], llm=mock)
    events = _collect(agent, "ping it", "no_policy")

    assert not any("EXPLORATION BUDGET POLICY" in c for call in mock.calls for c in call)
    assert any(ev.type == "turn_done" for ev in events)