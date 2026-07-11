"""Checkpoint serialization and replay engine for ahr.

Replay:
  Records LLM responses during a run, then replays them deterministically
  via MockChatModel — no actual LLM calls, seconds instead of minutes.

Checkpoint:
  Serializes agent session (messages + state) to JSON for resume.
"""

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from harness.core.types import (
    BaseMessage, HumanMessage, AIMessage, AIMessageChunk,
    ToolMessage, SystemMessage,
)

# ── Message serialization ──────────────────────────────────────


def message_to_dict(msg: BaseMessage) -> dict:
    """Serialize a message dataclass to a plain dict."""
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
    """Deserialize a dict back to a message dataclass."""
    t = d.get("type", "")
    content = d.get("content", "")
    if t == "human":
        return HumanMessage(content=content)
    if t == "ai":
        return AIMessage(
            content=content,
            tool_calls=d.get("tool_calls"),
            usage_metadata=d.get("usage_metadata"),
        )
    if t == "tool":
        return ToolMessage(
            content=content,
            tool_call_id=d.get("tool_call_id", ""),
            name=d.get("name", ""),
        )
    if t == "system":
        return SystemMessage(content=content)
    return HumanMessage(content=content)


def serialize_session(messages: list, state: dict) -> dict:
    return {
        "messages": [message_to_dict(m) for m in messages],
        "state": {k: v for k, v in state.items() if not k.startswith("_")},
    }


def deserialize_session(data: dict) -> tuple[list, dict]:
    messages = [message_from_dict(m) for m in data.get("messages", [])]
    state = dict(data.get("state", {}))
    return messages, state


def save_checkpoint(path: Path, messages: list, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = serialize_session(messages, state)
    path.write_text(json.dumps(data, ensure_ascii=False, default=str))


def load_checkpoint(path: Path) -> tuple[list, dict]:
    data = json.loads(path.read_text())
    return deserialize_session(data)


# ── MockChatModel (replay) ─────────────────────────────────────


class MockChatModel:
    """Replays recorded LLM responses — no actual API calls.

    Implements the same interface as ChatModel so the Agent loop
    can use it transparently.
    """

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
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

        # Yield the content as a single chunk
        chunk = AIMessageChunk(content=content)
        if tool_calls:
            chunk.tool_call_chunks = [
                {"id": tc.get("id", f"replay_{i}"), "name": tc["name"],
                 "index": i, "args": json.dumps(tc.get("args", {}))}
                for i, tc in enumerate(tool_calls)
            ]
        chunk.usage_metadata = {
            "input_tokens": resp.get("input_tokens", 0),
            "output_tokens": resp.get("output_tokens", 0),
            "total_tokens": resp.get("input_tokens", 0) + resp.get("output_tokens", 0),
        }
        yield chunk

    @property
    def replay_index(self) -> int:
        return self._idx

    @property
    def replay_count(self) -> int:
        return len(self._responses)


# ── Replay runner ──────────────────────────────────────────────


class ReplayRunner:
    """Drives a full agent replay from a recorded JSONL."""

    def __init__(self, jsonl_path: str):
        self.jsonl_path = jsonl_path
        self.mock = MockChatModel.from_jsonl(jsonl_path)
        self._events = self._load_events()

    def _load_events(self) -> list[dict]:
        events = []
        with open(self.jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        return events

    def summary(self) -> dict:
        from ahr.events.recorder import EventReplay
        return EventReplay(self.jsonl_path).summary()

    def tool_sequence(self) -> list[dict]:
        return [e for e in self._events if e.get("type") == "tool_call"]

    def errors(self) -> list[dict]:
        return [e for e in self._events if e.get("type") == "agent_error"]

    def completed(self) -> bool:
        return any(e.get("type") == "agent_complete" for e in self._events)
