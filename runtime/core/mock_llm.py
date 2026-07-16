"""MockLLMClient：用于确定性重放。

从 JSONL 文件读取 llm_response 事件并通过相同的 Agent astream_events
接口重放 — 不需要实际的 LLM 调用。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from runtime.core.types import AssistantMessageChunk, BaseMessage


class MockLLMClient:
    model_name: str = "mock"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses: list[dict[str, Any]] = responses
        self._idx_ref: list[int] = [0]
        self._tools: list[dict[str, Any]] | None = None
        self._last_timing: dict[str, Any] = {}
        self._last_usage: dict[str, Any] = {}

    @property
    def _idx(self) -> int:
        return self._idx_ref[0]

    @_idx.setter
    def _idx(self, value: int) -> None:
        self._idx_ref[0] = value

    @classmethod
    def from_events(cls, events: list[dict[str, Any]], thread_id: str = "main") -> MockLLMClient:
        return cls([
            e for e in events
            if e.get("type") == "llm_response" and e.get("thread_id", "main") == thread_id
        ])

    @classmethod
    def from_jsonl(cls, path: str, thread_id: str = "main") -> MockLLMClient:
        from runtime.events.recorder import load_events
        return cls.from_events(load_events(path), thread_id)

    def with_tools(self, tools: list[dict[str, Any]]) -> MockLLMClient:
        new = MockLLMClient(self._responses)
        new._idx_ref = self._idx_ref
        new._tools = tools
        new._last_timing = self._last_timing
        new._last_usage = self._last_usage
        return new

    async def astream(self, messages: list[BaseMessage]) -> AsyncIterator[AssistantMessageChunk]:
        if self._idx >= len(self._responses):
            yield AssistantMessageChunk(content="[replay exhausted]")
            return
        resp = self._responses[self._idx]
        self._idx += 1

        chunk = AssistantMessageChunk(content=resp.get("content", ""))
        tc = resp.get("tool_calls", [])
        if tc:
            chunk.tool_call_chunks = [
                {"id": c.get("id", f"replay_{i}"), "name": c["name"],
                 "index": i, "args": json.dumps(c.get("args", {}))}
                for i, c in enumerate(tc)
            ]
        usage = resp.get("usage", {})
        if usage:
            pt = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
            ct = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
            crt = usage.get("cache_read_tokens", 0) or 0
            it = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
            chunk.usage_metadata = {
                "input_tokens": it,
                "output_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cache_read_tokens": crt,
                "cost_details": usage.get("cost_details", {}),
            }
            cr = usage.get("cache_rate")
            if cr is not None:
                chunk.usage_metadata["cache_rate"] = cr
        yield chunk

    @property
    def replay_index(self) -> int:
        return self._idx

    @property
    def replay_count(self) -> int:
        return len(self._responses)
