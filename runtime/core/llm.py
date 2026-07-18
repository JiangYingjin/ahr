"""LLMClient — 独立 OpenAI 兼容的 LLM 客户端。

基于 httpx 直接实现，零 LangChain/LangGraph 依赖。
支持流式、工具调用、推理 token 提取。
"""

from __future__ import annotations

import json
from typing import AsyncIterator, Protocol, runtime_checkable

import httpx

from runtime.core.types import (
    AssistantMessageChunk, BaseMessage, ToolCall, ToolInfo,
)


@runtime_checkable
class LLMProtocol(Protocol):
    model_name: str

    def with_tools(self, tools: list) -> LLMProtocol: ...

    async def astream(self, messages: list[BaseMessage]) -> AsyncIterator[AssistantMessageChunk]: ...


def _to_openai_schema(tool: object) -> dict:
    if hasattr(tool, "to_openai_spec"):
        return tool.to_openai_spec()
    schema = getattr(tool, "args_schema", None)
    params = {"type": "object", "properties": {}}
    if hasattr(schema, "schema"):
        s = schema.schema()
        params = {"type": "object", "properties": s.get("properties", {}), "required": s.get("required", [])}
    return {
        "type": "function",
        "function": {"name": getattr(tool, "name", ""), "description": getattr(tool, "description", ""), "parameters": params},
    }


def _tool_call_to_dict(tc: ToolCall | dict) -> dict:
    if isinstance(tc, ToolCall):
        return {"id": tc.id, "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.args)}}
    return {"id": tc.get("id", ""), "type": "function",
            "function": {"name": tc.get("name", ""), "arguments": json.dumps(tc.get("args", {}))}}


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
            d["tool_calls"] = [_tool_call_to_dict(tc) for tc in m.tool_calls]
            d["content"] = None
            kw = getattr(m, "additional_kwargs", None) or {}
            if kw.get("reasoning_content"):
                d["reasoning_content"] = kw["reasoning_content"]
        if role == "tool":
            d["tool_call_id"] = getattr(m, "tool_call_id", "")
            d["name"] = getattr(m, "name", "")
        result.append(d)
    return result


class LLMClient:
    def __init__(self, model_name: str = "", api_key: str = "", base_url: str = "", temperature: float = 0):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self._tools: list[dict] | None = None
        self._last_usage: dict = {}
        self._last_timing: dict = {}

    def with_tools(self, tools: list) -> LLMClient:
        new = LLMClient(model_name=self.model_name, api_key=self.api_key,
                        base_url=self.base_url, temperature=self.temperature)
        new._tools = [_to_openai_schema(t) for t in tools]
        return new

    async def astream(self, messages: list) -> AsyncIterator[AssistantMessageChunk]:
        import time
        req_start: float = time.monotonic()
        body: dict = self._build_body(messages, stream=True)
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                if resp.status_code != 200:
                    import sys
                    body_text = await resp.aread()
                    print(f"\n[LLM 400] status={resp.status_code} body={body_text.decode()[:2000]}", file=sys.stderr)
                    print(f"[LLM 400] request messages count={len(body['messages'])}", file=sys.stderr)
                    last_msg = body['messages'][-1] if body['messages'] else {}
                    print(f"[LLM 400] last msg role={last_msg.get('role','?')} type={type(messages[-1]).__name__ if messages else '?'}", file=sys.stderr)
                    print(f"[LLM 400] has tools={bool(body.get('tools'))}", file=sys.stderr)
                    async for chunk in self._parse_sse_async(resp.aiter_lines(), req_start):
                        yield chunk
                    return
                async for chunk in self._parse_sse_async(resp.aiter_lines(), req_start):
                    yield chunk

    async def _parse_sse_async(self, lines: AsyncIterator[bytes | str], req_start: float | None = None) -> AsyncIterator[AssistantMessageChunk]:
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
            msg: AssistantMessageChunk | None = self._delta_to_chunk(delta)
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
            "ttft_ms": ttft_ms, "total_duration_ms": total_duration_ms, "tps": tps,
            "output_tokens": output_tokens, "total_chars": total_chars, "generation_id": gen_id,
        }

    def _delta_to_chunk(self, delta: dict) -> AssistantMessageChunk | None:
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
        kw: dict = {"content": content, "tool_call_chunks": tool_call_chunks}
        if reasoning:
            kw.setdefault("additional_kwargs", {})["reasoning"] = reasoning
        return AssistantMessageChunk(**kw)

    def _build_body(self, messages: list, stream: bool) -> dict:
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
    pass


def get_llm(settings: object = None, model: str | None = None, temperature: float = 0) -> LLMClient:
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
