"""Event recording + state reconstruction: each unique behavior tested exactly once."""

import json, tempfile
from pathlib import Path

from harness.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from harness.events.recorder import EventRecorder, load_events, reconstruct_state
from harness.core.types import HumanMessage, AIMessage, ToolMessage, SystemMessage


class TestEventRecorder:
    def test_write_and_read(self, tmp_path):
        path = tmp_path / "events.jsonl"
        with EventRecorder(str(path)) as rec:
            rec.record(SessionInit(system_prompt="", tools=[], model="m"))
            rec.record(UserMessage(content="hi"))
        events = load_events(str(path))
        assert len(events) == 2
        assert events[0]["type"] == "session_init"
        assert events[1]["type"] == "user_message"

    def test_per_thread_seq(self, tmp_path):
        path = tmp_path / "events.jsonl"
        with EventRecorder(str(path)) as rec:
            rec.record(UserMessage(content="m"), thread_id="main")
            rec.record(UserMessage(content="w"), thread_id="worker_1")
        m = [e for e in load_events(str(path)) if e["thread_id"] == "main"]
        w = [e for e in load_events(str(path)) if e["thread_id"] == "worker_1"]
        assert m[0]["seq"] == 1 and w[0]["seq"] == 1


class TestReconstruct:
    def test_basic(self):
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1, "system_prompt": "", "tools": [], "model": ""},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "hi"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "ok", "tool_calls": []},
            {"type": "agent_done", "thread_id": "main", "seq": 4, "events": 3, "tool_calls": 0, "total_tokens": 0},
        ]
        s = reconstruct_state(events)
        assert s.state["step_count"] == 1
        assert len(s.messages) >= 2

    def test_up_to_seq(self):
        events = [{"type": "session_init", "thread_id": "m", "seq": 1, "system_prompt": "", "tools": [], "model": ""},
                  {"type": "user_message", "thread_id": "m", "seq": 2, "content": "hi"},
                  {"type": "llm_response", "thread_id": "m", "seq": 3, "content": "ok", "tool_calls": []}]
        s = reconstruct_state(events, thread_id="m", up_to_seq=3)
        assert s.state["step_count"] == 0  # llm_response excluded (seq >= 3)

    def test_pending_tool_calls(self):
        events = [
            {"type": "session_init", "thread_id": "m", "seq": 1, "system_prompt": "", "tools": [], "model": ""},
            {"type": "user_message", "thread_id": "m", "seq": 2, "content": "do"},
            {"type": "llm_response", "thread_id": "m", "seq": 3, "content": "",
             "tool_calls": [{"name": "echo", "args": {"text": "x"}, "id": "c1"}]},
        ]
        s = reconstruct_state(events)
        assert len(s.pending_tool_calls) == 1

    def test_multi_thread(self):
        events = [
            {"type": "session_init", "thread_id": "m", "seq": 1, "system_prompt": "", "tools": [], "model": ""},
            {"type": "user_message", "thread_id": "m", "seq": 2, "content": "hi"},
            {"type": "llm_response", "thread_id": "m", "seq": 3, "content": "reply", "tool_calls": []},
            {"type": "llm_response", "thread_id": "w", "seq": 1, "content": "work", "tool_calls": []},
        ]
        s = reconstruct_state(events, thread_id="m")
        assert "reply" in str(s.messages)  # main thread has the user+llm messages


class TestMockChatModel:
    def test_from_events_and_astream(self):
        from harness.events.checkpoint import MockChatModel
        m = MockChatModel([{"content": "hi", "tool_calls": []}])
        assert m.replay_count == 1
        import asyncio
        chunks = asyncio.run(_collect(m))
        assert "hi" in chunks[0]

    def test_exhausted(self):
        from harness.events.checkpoint import MockChatModel
        m = MockChatModel([])
        assert m.replay_index == m.replay_count == 0


async def _collect(m):
    r = []
    async for c in m.astream([]):
        r.append(c.content or "")
    return r
