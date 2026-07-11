"""Checkpoint serialization, MockChatModel replay, and resume support.

Architecture:
  Recording:  JSONL records every llm_response (content + tool_calls + usage)
  Replay:     MockChatModel reads JSONL, Agent runs normally with mock LLM
  Checkpoint: Serializes _sessions (messages + state) for crash recovery
"""

import json
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from harness.core.types import (
    BaseMessage, HumanMessage, AIMessage, AIMessageChunk,
    ToolMessage, SystemMessage,
)


# ── Message serialization ──────────────────────────────────────


def message_to_dict(msg: BaseMessage) -> dict:
    d = {"type": msg.type, "content": msg.content}
    if isinstance(msg, AIMessage):
        if msg.tool_calls:
            d["tool_calls"] = msg.tool_calls
        if msg.usage_metadata:
            d["usage_metadata"] = msg.usage_metadata
    if isinstance(msg, ToolMessage):
        d["tool_call_id"] = msg.tool_call_id
        d["name"] = msg.name
    return d


def message_from_dict(d: dict) -> BaseMessage:
    t, content = d.get("type", ""), d.get("content", "")
    if t == "human":
        return HumanMessage(content=content)
    if t == "ai":
        return AIMessage(content=content, tool_calls=d.get("tool_calls"),
                         usage_metadata=d.get("usage_metadata"))
    if t == "tool":
        return ToolMessage(content=content, tool_call_id=d.get("tool_call_id", ""),
                           name=d.get("name", ""))
    if t == "system":
        return SystemMessage(content=content)
    return HumanMessage(content=content)


def serialize_session(messages: list, state: dict) -> dict:
    return {
        "messages": [message_to_dict(m) for m in messages],
        "state": {k: v for k, v in state.items() if not k.startswith("_")},
        "step_offset": state.get("step_count", 0),
    }


def deserialize_session(data: dict) -> tuple[list, dict, int]:
    messages = [message_from_dict(m) for m in data.get("messages", [])]
    state = dict(data.get("state", {}))
    step_offset = data.get("step_offset", 0)
    return messages, state, step_offset


def save_checkpoint(path: Path, messages: list, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = serialize_session(messages, state)
    path.write_text(json.dumps(data, ensure_ascii=False, default=str))


def load_checkpoint(path: Path) -> tuple[list, dict, int]:
    return deserialize_session(json.loads(path.read_text()))


# ── MockChatModel ──────────────────────────────────────────────


class MockChatModel:
    """Emulates ChatModel.astream() from recorded JSONL responses.

    Agent calls llm.astream(messages) → yields AIMessageChunk(s)
    with the recorded content, tool_call_chunks, and usage_metadata.

    Tool execution is REAL — only LLM is mocked.
    """

    def __init__(self, responses: list[dict]):
        self._responses = responses
        self._idx = 0
        self._tools: Optional[list[dict]] = None

    @classmethod
    def from_jsonl(cls, path: str) -> "MockChatModel":
        responses = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                if ev.get("type") == "llm_response":
                    responses.append(ev)
        return cls(responses)

    def bind_tools(self, tools: list) -> "MockChatModel":
        self._tools = tools
        return self

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        if self._idx >= len(self._responses):
            yield AIMessageChunk(content="[replay exhausted]")
            return
        resp = self._responses[self._idx]
        self._idx += 1

        content = resp.get("content", "")
        tool_calls = resp.get("tool_calls", [])
        usage = resp.get("usage", {}) or {}

        chunk = AIMessageChunk(content=content)
        if tool_calls:
            chunk.tool_call_chunks = [
                {"id": tc.get("id", f"replay_{i}"), "name": tc["name"],
                 "index": i, "args": json.dumps(tc.get("args", {}))}
                for i, tc in enumerate(tool_calls)
            ]
        chunk.usage_metadata = {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        } if usage else resp.get("usage_metadata", {})
        yield chunk

    @property
    def replay_index(self) -> int:
        return self._idx

    @property
    def replay_count(self) -> int:
        return len(self._responses)

    @property
    def exhausted(self) -> bool:
        return self._idx >= len(self._responses)
