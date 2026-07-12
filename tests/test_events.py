"""Tests for Event Sourcing — schema, recorder, reconstruct."""

import json
import os
import tempfile

from ahr.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from ahr.events.recorder import EventRecorder, load_events, reconstruct_state, thread_events
from harness.core.types import HumanMessage, AIMessage, ToolMessage, SystemMessage


# ── Schema ──────────────────────────────────────────────────────


class TestEventSchema:
    def test_session_init_fields(self):
        e = SessionInit(system_prompt="你是一个助手", tools=["read_file", "write_file"], model="gpt-4")
        d = e.to_dict()
        assert d["type"] == "session_init"
        assert d["system_prompt"] == "你是一个助手"
        assert d["tools"] == ["read_file", "write_file"]
        assert d["model"] == "gpt-4"
        assert d["event_version"] == 1
        assert d["seq"] == 0  # default before recorder assigns
        assert "ts" in d
        assert "run_id" in d

    def test_user_message_fields(self):
        e = UserMessage(content="写排序算法")
        d = e.to_dict()
        assert d["type"] == "user_message"
        assert d["content"] == "写排序算法"

    def test_llm_response_fields(self):
        e = LLMResponse(content="我来写", tool_calls=[{"name": "write_file", "args": {"path": "a.py"}}],
                        usage={"input_tokens": 100, "output_tokens": 50})
        d = e.to_dict()
        assert d["type"] == "llm_response"
        assert len(d["tool_calls"]) == 1
        assert d["usage"]["input_tokens"] == 100

    def test_tool_result_fields(self):
        e = ToolResult(content="成功", tool="write_file", tool_call_id="call_1", success=True)
        d = e.to_dict()
        assert d["type"] == "tool_result"
        assert d["tool"] == "write_file"
        assert d["success"] is True

    def test_agent_done_fields(self):
        e = AgentDone(steps=5, tool_calls=3, total_tokens=1000)
        d = e.to_dict()
        assert d["steps"] == 5
        assert d["tool_calls"] == 3
        assert d["total_tokens"] == 1000

    def test_to_jsonl_roundtrip(self):
        e = SessionInit(system_prompt="助手")
        line = e.to_jsonl()
        d = json.loads(line)
        assert d["type"] == "session_init"
        assert d["system_prompt"] == "助手"

    def test_event_version_default(self):
        e = UserMessage(content="hi")
        assert e.event_version == 1

    def test_default_run_id_generated(self):
        e1, e2 = SessionInit(), SessionInit()
        assert e1.run_id
        assert e1.run_id != e2.run_id


# ── Recorder ────────────────────────────────────────────────────


class TestEventRecorder:
    def test_write_and_read(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name

        try:
            with EventRecorder(path) as rec:
                rec.record(SessionInit(system_prompt="助手"))
                rec.record(UserMessage(content="hello"))
                rec.record(LLMResponse(content="hi"))

            events = load_events(path)
            assert len(events) == 3
            assert events[0]["type"] == "session_init"
            assert events[0]["seq"] == 1
            assert events[1]["seq"] == 2
            assert events[2]["seq"] == 3
        finally:
            os.unlink(path)

    def test_per_thread_seq(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name

        try:
            with EventRecorder(path) as rec:
                rec.record(SessionInit(system_prompt="助手"), thread_id="main")
                rec.record(SessionInit(system_prompt="子Agent"), thread_id="worker")

            events = load_events(path)
            main = thread_events(events, "main")
            worker = thread_events(events, "worker")
            assert len(main) == 1
            assert main[0]["seq"] == 1
            assert len(worker) == 1
            assert worker[0]["seq"] == 1
        finally:
            os.unlink(path)

    def test_count(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name

        try:
            with EventRecorder(path) as rec:
                rec.record(SessionInit())
                rec.record(UserMessage(content="hi"))
            assert rec.count == 2
        finally:
            os.unlink(path)

    def test_run_id_consistent(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name

        try:
            with EventRecorder(path) as rec:
                rec.record(SessionInit())
                rec.record(UserMessage(content="a"))
                rec.record(LLMResponse(content="b"))
            events = load_events(path)
            run_ids = {e["run_id"] for e in events}
            assert len(run_ids) == 1, f"run_id 不一致: {run_ids}"
        finally:
            os.unlink(path)


# ── Reconstruct ─────────────────────────────────────────────────


class TestReconstruct:
    def _events(self):
        return [
            {"type": "session_init", "thread_id": "main", "seq": 1, "system_prompt": "助手"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "写排序"},
            {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "我来写",
             "tool_calls": [{"name": "write_file", "args": {"path": "sort.py"}, "id": "c1"}],
             "usage": {"input_tokens": 100, "output_tokens": 50}},
            {"type": "tool_result", "thread_id": "main", "seq": 4, "content": "成功",
             "tool": "write_file", "tool_call_id": "c1", "success": True},
            {"type": "llm_response", "thread_id": "main", "seq": 5, "content": "完成了",
             "usage": {"input_tokens": 10, "output_tokens": 5}},
            {"type": "agent_done", "thread_id": "main", "seq": 6, "steps": 2},
        ]

    def test_basic_reconstruct(self):
        messages, state, pending = reconstruct_state(self._events())
        assert not pending, f"unexpected pending tool_calls"
        assert len(messages) == 5  # system + human + ai + tool + ai
        assert isinstance(messages[0], SystemMessage)
        assert messages[0].content == "助手"
        assert isinstance(messages[1], HumanMessage)
        assert messages[1].content == "写排序"
        assert isinstance(messages[2], AIMessage)
        assert messages[2].tool_calls == [{"name": "write_file", "args": {"path": "sort.py"}, "id": "c1"}]
        assert isinstance(messages[3], ToolMessage)
        assert messages[3].content == "成功"
        assert isinstance(messages[4], AIMessage)
        assert messages[4].content == "完成了"

    def test_reconstruct_state(self):
        _, state, _ = reconstruct_state(self._events())
        assert state["step_count"] == 2
        assert state["tool_calls"] == 1
        assert state["total_tokens"] == 165  # 150 + 15
        assert state["done"] is True

    def test_reconstruct_up_to_seq(self):
        messages, state, _ = reconstruct_state(self._events(), up_to_seq=5)
        assert len(messages) == 4  # system + human + ai + tool (seq 1-4, no agent_done)
        assert state["step_count"] == 1  # only first llm_response

    def test_reconstruct_empty(self):
        messages, state, _ = reconstruct_state([])
        assert messages == []
        assert state["step_count"] == 0

    def test_worker_thread_isolation(self):
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1, "system_prompt": "主"},
            {"type": "session_init", "thread_id": "worker", "seq": 1, "system_prompt": "工"},
            {"type": "user_message", "thread_id": "main", "seq": 2, "content": "任务"},
        ]
        main_m, main_s, _ = reconstruct_state(events, "main")
        worker_m, worker_s, _ = reconstruct_state(events, "worker")
        assert len(main_m) == 2  # system + human
        assert len(worker_m) == 1  # system only

    def test_tool_error_recorded(self):
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1, "system_prompt": "助手"},
            {"type": "tool_result", "thread_id": "main", "seq": 2, "content": "失败",
             "tool": "bash", "tool_call_id": "c1", "success": False},
            {"type": "agent_done", "thread_id": "main", "seq": 3, "steps": 0, "errors": ["bash: permission denied"]},
        ]
        _, state, _ = reconstruct_state(events)
        assert len(state["errors"]) == 2  # tool failed + agent_done error

    def test_llm_response_no_usage(self):
        events = [
            {"type": "session_init", "thread_id": "main", "seq": 1, "system_prompt": "助手"},
            {"type": "llm_response", "thread_id": "main", "seq": 2, "content": "hi"},
        ]
        messages, state, _ = reconstruct_state(events)
        assert messages[1].content == "hi"
        assert state["total_tokens"] == 0

    def test_reconstruct_roundtrip_with_recorder(self):
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            with EventRecorder(path) as rec:
                rec.record(SessionInit(system_prompt="助手"))
                rec.record(UserMessage(content="任务"))
                rec.record(LLMResponse(content="完成", tool_calls=[], usage={"input_tokens": 50, "output_tokens": 10}))
                rec.record(AgentDone(steps=1, tool_calls=0, total_tokens=60))

            events = load_events(path)
            messages, state, _ = reconstruct_state(events)
            assert len(messages) == 3  # system + human + ai
            assert state["step_count"] == 1
            assert state["total_tokens"] == 60
        finally:
            os.unlink(path)

    def test_thread_events_sorted(self):
        events = [
            {"type": "llm_response", "thread_id": "main", "seq": 3},
            {"type": "session_init", "thread_id": "main", "seq": 1},
            {"type": "user_message", "thread_id": "main", "seq": 2},
        ]
        filtered = thread_events(events, "main")
        assert [e["seq"] for e in filtered] == [1, 2, 3]


# ── MockChatModel ──────────────────────────────────────────────


class TestMockChatModel:
    def test_from_events(self):
        from ahr.events.checkpoint import MockChatModel
        events = [
            {"type": "llm_response", "thread_id": "main", "seq": 1, "content": "hello",
             "tool_calls": [], "usage": {"input_tokens": 10, "output_tokens": 5}},
        ]
        model = MockChatModel.from_events(events)
        assert model.replay_count == 1
        assert model.replay_index == 0

    def test_from_events_filters_other_types(self):
        from ahr.events.checkpoint import MockChatModel
        events = [
            {"type": "session_init", "seq": 1},
            {"type": "llm_response", "seq": 2, "content": "hi"},
            {"type": "tool_result", "seq": 3},
        ]
        model = MockChatModel.from_events(events)
        assert model.replay_count == 1

    def test_astream_yields_content(self):
        import asyncio
        from ahr.events.checkpoint import MockChatModel
        model = MockChatModel.from_events([
            {"type": "llm_response", "content": "hello world", "tool_calls": [], "usage": {}},
        ])

        async def run():
            chunks = []
            async for chunk in model.astream([]):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(run())
        assert len(chunks) == 1
        assert chunks[0].content == "hello world"

    def test_exhausted(self):
        from ahr.events.checkpoint import MockChatModel
        model = MockChatModel([])
        assert model.replay_index == model.replay_count
        assert model.replay_count == 0

    def test_bind_tools_returns_self(self):
        from ahr.events.checkpoint import MockChatModel
        model = MockChatModel([])
        result = model.bind_tools(["tool1"])
        assert result is model
