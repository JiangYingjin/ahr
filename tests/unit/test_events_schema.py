"""Tests for Event Sourcing — schema, recorder, reconstruct."""

import json
import os
import tempfile

from runtime.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, TurnDone
from runtime.events.recorder import EventRecorder, load_events, reconstruct_state, thread_events, ReconstructedSession
from runtime.core.types import AssistantMessage, ToolMessage, SystemMessage


# ── Schema ──────────────────────────────────────────────────────


class TestEventSchema:
    def test_session_init_fields(self):
        e = SessionInit(system_prompt="你是一个助手", tools=["read_file", "write_file"], model="gpt-4")
        d = e.to_dict()
        assert d["type"] == "session_init"
        assert d["system_prompt"] == "你是一个助手"
        assert d["tools"] == ["read_file", "write_file"]
        assert d["model"] == "gpt-4"
        assert d["seq"] == 0  # default before recorder assigns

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

    def test_turn_done_fields(self):
        e = TurnDone(steps=3, tool_calls=3, total_tokens=1000)
        d = e.to_dict()
        assert "events" not in d, "events field removed"
        assert d["steps"] == 3
        assert d["tool_calls"] == 3
        assert d["total_tokens"] == 1000

    def test_to_jsonl_roundtrip(self):
        e = SessionInit(system_prompt="助手")
        line = e.to_jsonl()
        d = json.loads(line)
        assert d["type"] == "session_init"
        assert d["system_prompt"] == "助手"

    def test_run_id_not_in_event(self):
        """run_id is stored per directory, not per event (no longer in schema)."""
        e = SessionInit()
        assert "run_id" not in e.to_dict()


# ── Recorder ────────────────────────────────────────────────────


