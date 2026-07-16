"""LLMClient — 独立 OpenAI 兼容的 LLM 客户端。

基于 httpx 直接实现，零 LangChain/LangGraph 依赖。
支持流式、工具调用、推理 token 提取。
"""

from __future__ import annotations

import json
from typing import AsyncIterator, Optional, Protocol, runtime_checkable

import httpx

from runtime.core.types import (
    AssistantMessageChunk, BaseMessage, ToolInfo,
)


@runtime_checkable
class LLMProtocol(Protocol):
    """LLM 客户端的公共契约。Agent 只依赖此接口。"""
    model_name: str

    def with_tools(self, tools: list) -> LLMProtocol: ...

    async def astream(self, messages: list[BaseMessage]) -> AsyncIterator[AssistantMessageChunk]: ...


def _to_openai_schema(tool: ToolInfo) -> dict:
    """将工具（ToolInfo 或 BaseTool 类）转换为 OpenAI 工具格式。"""
    if hasattr(tool, "to_openai_spec"):
        return tool.to_openai_spec()
    schema = getattr(tool, "args_schema", None)
    params = {"type": "object", "properties": {}}
    if hasattr(schema, "schema"):
        s = schema.schema()
        params = {"type": "object", "properties": s.get("properties", {}), "required": s.get("required", [])}
    return {
        "type": "function",
        "function": {"name": tool.name, "description": getattr(tool, "description", ""), "parameters": params},
    }


def _msgs_to_openai(messages: list) -> list[dict]:
    result = []
    for m in messages:
        if isinstance(m, tuple):
            role, content = m
            result.append({"role": role, "content": str(content)})
            continue
        if isinstance(m, dict):
            result.append(m)
            continue
        role = getattr(m, "type", "user")
        content = m.content if hasattr(m, "content") else str(m)
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict)) or ""
        d = {"role": role, "content": content}
        if hasattr(m, "tool_calls") and m.tool_calls:
            d["tool_calls"] = [
                {"id": tc.get("id", ""), "type": "function",
                 "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args", {}))}}
                for tc in m.tool_calls
            ]
        if role == "tool":
            d["tool_call_id"] = getattr(m, "tool_call_id", "")
            d["name"] = getattr(m, "name", "")
        result.append(d)
    return result


class LLMClient:
    """基于原始 httpx 的 OpenAI 兼容聊天模型。

    无 LangChain/LangGraph 依赖。支持流式、工具调用、
    推理 token 提取和用量追踪。
    """

    def __init__(self, model_name: str = "", api_key: str = "", base_url: str = "", temperature: float = 0):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self._tools: Optional[list[dict]] = None
        self._last_usage: dict = {}
        self._last_timing: dict = {}

    def with_tools(self, tools: list) -> LLMClient:
        """返回绑定工具集的新实例，不修改原实例。"""
        new = LLMClient.__new__(LLMClient)
        new.__dict__.update(self.__dict__)
        new._tools = [_to_openai_schema(t) for t in tools]
        return new

    # ── 流式 ──────────────────────────────────────────────────────────

    async def astream(self, messages: list) -> AsyncIterator[AssistantMessageChunk]:
        """异步流式调用 LLM，逐 chunk 产出。"""
        import time
        req_start: float = time.monotonic()
        body: dict = self._build_body(messages, stream=True)
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                async for chunk in self._parse_sse_async(resp.aiter_lines(), req_start):
                    yield chunk

    # ── SSE 解析 ──────────────────────────────────────────────────────

    async def _parse_sse_async(self, lines: AsyncIterator[bytes | str], req_start: float | None = None) -> AsyncIterator[AssistantMessageChunk]:
        """异步逐行解析 SSE 流，chunk 到即产出，记录 TTFT/总耗时/TPS。"""
        import time
        if req_start is None:
            req_start = time.monotonic()
        first_token_time: float | None = None
        total_chars: int = 0
        usage: dict = {}
        usage_final: dict = {}
        yielded: bool = False
        gen_id: str = ""
        async for raw in lines:
            line: str = raw.decode() if isinstance(raw, bytes) else raw
            line = line.strip()
            if not line or line.startswith(":") or line == "data: [DONE]":
                continue
            if not line.startswith("data: "):
                continue
            try:
                chunk_data: dict = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if not gen_id:
                gen_id = chunk_data.get("generation_id", "") or chunk_data.get("id", "")
            if "usage" in chunk_data:
                u: dict = chunk_data["usage"]
                usage = u
                if u.get("prompt_tokens", 0) > 0 or u.get("total_tokens", 0) > 0:
                    usage_final = u
            choices: list = chunk_data.get("choices", [])
            if not choices:
                continue
            delta: dict = choices[0].get("delta", {})
            msg: Optional[AssistantMessageChunk] = self._delta_to_chunk(delta)
            if msg:
                now: float = time.monotonic()
                if first_token_time is None:
                    first_token_time = now
                total_chars += len(msg.content or "")
                yield msg
                yielded = True
        if not yielded:
            yield AssistantMessageChunk(content="")
        total_duration: float = time.monotonic() - req_start
        total_duration_ms: float = round(total_duration * 1000, 1)
        ttft: float = first_token_time - req_start if first_token_time else 0.0
        ttft_ms: float = round(ttft * 1000, 1)
        output_tokens: int = (usage_final or usage).get("completion_tokens", 0) or (usage_final or usage).get("output_tokens", 0) or 0
        decode_duration: float = total_duration - ttft
        tps: float = round(output_tokens / decode_duration, 1) if decode_duration > 0 and output_tokens > 0 else 0.0
        self._last_usage = usage_final if usage_final else usage
        self._last_timing = {
            "ttft_ms": ttft_ms,
            "total_duration_ms": total_duration_ms,
            "tps": tps,
            "output_tokens": output_tokens,
            "total_chars": total_chars,
            "generation_id": gen_id,
        }

    def _delta_to_chunk(self, delta: dict) -> Optional[AssistantMessageChunk]:
        """将 SSE delta 转为 AssistantMessageChunk。"""
        content = delta.get("content", "") or ""
        reasoning = delta.get("reasoning", "") or ""
        tool_call_chunks = []
        for tc in delta.get("tool_calls", []):
            tool_call_chunks.append({
                "name": tc.get("function", {}).get("name", ""),
                "args": tc.get("function", {}).get("arguments", ""),
                "id": tc.get("id", ""),
                "index": tc.get("index", 0),
            })
        if not content and not reasoning and not tool_call_chunks:
            return None
        kw = {"content": content, "tool_call_chunks": tool_call_chunks}
        if reasoning:
            kw.setdefault("additional_kwargs", {})["reasoning"] = reasoning
        return AssistantMessageChunk(**kw)

    # ── HTTP 核心 ──────────────────────────────────────────────────────

    def _build_body(self, messages: list, stream: bool) -> dict:
        """构建 OpenAI API 请求体。"""
        body = {
            "model": self.model_name,
            "messages": _msgs_to_openai(messages),
            "temperature": self.temperature,
            "stream": stream,
        }
        if self._tools:
            body["tools"] = self._tools
        return body


class ConfigurationError(Exception):
    """LLM 配置缺失或无效。调用方应捕获并决定处理方式。"""


# ── 工厂函数 ──────────────────────────────────────────────────────────────


def get_llm(settings: object = None, model: str | None = None, temperature: float = 0) -> LLMClient:
    """从 settings 构建 LLMClient 实例。

    Args:
        settings: Settings 实例（或具有 openai_api_key/openai_api_base/model_name 属性的对象）。
                  默认为 runtime.settings 的全局单例。
        model: 可选模型名覆盖。
        temperature: 温度参数。
    """
    if settings is None:
        from runtime.settings import settings as _s
        settings = _s

    if not settings.openai_api_key or not settings.openai_api_base or not settings.model_name:
        raise ConfigurationError(
            "Missing LLM configuration. Create a .env file with:\n"
            "  OPENAI_API_KEY=<your-key>\n"
            "  OPENAI_API_BASE=<your-base-url>\n"
            "  MODEL_NAME=<your-model>"
        )
    return LLMClient(
        model_name=model or settings.model_name,
        api_key=settings.openai_api_key,
        base_url=settings.openai_api_base,
        temperature=temperature,
    )
