"""MockChatModel for deterministic replay.

Reads llm_response events from a JSONL file and replays them
via the same Agent astream_events interface — no actual LLM calls.
"""

import json
from pathlib import Path
from typing import AsyncIterator, Optional

from harness.core.types import AIMessageChunk


class MockChatModel:
    """Emulates ChatModel.astream() from recorded JSONL responses.

    Agent calls llm.astream(messages) → yields AIMessageChunk(s)
    with recorded content, tool_call_chunks, and usage_metadata.
    """

    def __init__(self, responses: list[dict]):
        self._responses = responses
        self._idx = 0
        self._tools: Optional[list[dict]] = None

    @classmethod
    def from_events(cls, events: list[dict], thread_id: str = "main") -> "MockChatModel":
        return cls([
            e for e in events
            if e.get("type") == "llm_response" and e.get("thread_id", "main") == thread_id
        ])

    @classmethod
    def from_jsonl(cls, path: str, thread_id: str = "main") -> "MockChatModel":
        from ahr.events.recorder import load_events
        return cls.from_events(load_events(path), thread_id)

    def bind_tools(self, tools: list) -> "MockChatModel":
        self._tools = tools
        return self

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        if self._idx >= len(self._responses):
            yield AIMessageChunk(content="[replay exhausted]")
            return
        resp = self._responses[self._idx]
        self._idx += 1

        chunk = AIMessageChunk(content=resp.get("content", ""))
        tc = resp.get("tool_calls", [])
        if tc:
            chunk.tool_call_chunks = [
                {"id": c.get("id", f"replay_{i}"), "name": c["name"],
                 "index": i, "args": json.dumps(c.get("args", {}))}
                for i, c in enumerate(tc)
            ]
        usage = resp.get("usage", {})
        if usage:
            chunk.usage_metadata = {
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            }
        yield chunk

    @property
    def replay_index(self) -> int:
        return self._idx

    @property
    def replay_count(self) -> int:
        return len(self._responses)
