"""MockChatModel：用于确定性重放。

从 JSONL 文件读取 llm_response 事件并通过相同的 Agent astream_events
接口重放 — 不需要实际的 LLM 调用。
"""

import json
from pathlib import Path
from typing import AsyncIterator, Optional

from harness.core.types import AIMessageChunk


class MockChatModel:
    """从记录的 JSONL 响应模拟 ChatModel.astream()。

    Agent 调用 llm.astream(messages) → 生成 AIMessageChunk，
    包含记录的 content、tool_call_chunks 和 usage_metadata。
    """

    def __init__(self, responses: list[dict]):
        self._responses = responses
        self._idx = 0
        self._tools: Optional[list[dict]] = None

    @classmethod
    def from_events(cls, events: list[dict], thread_id: str = "main") -> "MockChatModel":
        """从事件列表构建 MockChatModel，筛选指定 thread_id 的 llm_response 事件。"""
        return cls([
            e for e in events
            if e.get("type") == "llm_response" and e.get("thread_id", "main") == thread_id
        ])

    @classmethod
    def from_jsonl(cls, path: str, thread_id: str = "main") -> "MockChatModel":
        """从 JSONL 文件直接加载事件并构建 MockChatModel。"""
        from harness.events.recorder import load_events
        return cls.from_events(load_events(path), thread_id)

    def bind_tools(self, tools: list) -> "MockChatModel":
        """绑定工具列表（兼容 ChatModel 接口）。"""
        self._tools = tools
        return self

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        """模拟流式响应：按索引从记录中依次返回 AIMessageChunk。"""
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
        """当前重放索引位置。"""
        return self._idx

    @property
    def replay_count(self) -> int:
        """可重放的响应总数。"""
        return len(self._responses)
