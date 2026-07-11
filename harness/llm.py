"""LiteChatModel — standalone OpenAI-compatible LLM client.

Direct httpx implementation, zero LangChain/LangGraph dependencies.
Supports streaming, tool calling, reasoning token extraction.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Iterator, Optional

import httpx

from harness.core.types import (
    AIMessage, AIMessageChunk, BaseMessage, HumanMessage,
    messages_to_openai,
)


ROLE_MAP = {
    "human": "user", "ai": "assistant", "system": "system",
    "tool": "tool", "user": "user", "assistant": "assistant",
}


def _to_openai_schema(tool) -> dict:
    """Convert a tool (ToolInfo or BaseTool-like) to OpenAI tool format."""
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
            result.append({"role": ROLE_MAP.get(role, role), "content": str(content)})
            continue
        if isinstance(m, dict):
            result.append(m)
            continue
        role = ROLE_MAP.get(getattr(m, "type", "user"), "user")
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


class LiteChatModel:
    """OpenAI-compatible chat model using raw httpx.

    No LangChain/LangGraph dependencies. Supports streaming, tool calling,
    reasoning token extraction, and usage tracking.
    """

    def __init__(self, model_name: str = "", api_key: str = "", base_url: str = "", temperature: float = 0):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self._tools: Optional[list[dict]] = None
        self._last_usage: dict = {}

    def bind_tools(self, tools: list) -> "LiteChatModel":
        schemas = [_to_openai_schema(t) for t in tools]
        object.__setattr__(self, "_tools", schemas)
        return self

    # ── non-streaming ──────────────────────────────────────────────────

    def invoke(self, messages: list) -> AIMessage:
        resp = self._request(messages, stream=False)
        usage = resp.get("usage", {})
        self._last_usage = usage
        choice = resp["choices"][0]["message"]
        msg = AIMessage(content=choice.get("content", "") or "")
        if usage:
            msg.usage_metadata = {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }
        if choice.get("tool_calls"):
            msg.tool_calls = [
                {"name": tc["function"]["name"], "args": json.loads(tc["function"]["arguments"]), "id": tc["id"]}
                for tc in choice["tool_calls"]
            ]
        return msg

    async def ainvoke(self, messages: list) -> AIMessage:
        resp = await self._arequest(messages, stream=False)
        usage = resp.get("usage", {})
        self._last_usage = usage
        choice = resp["choices"][0]["message"]
        msg = AIMessage(content=choice.get("content", "") or "")
        if usage:
            msg.usage_metadata = {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }
        if choice.get("tool_calls"):
            msg.tool_calls = [
                {"name": tc["function"]["name"], "args": json.loads(tc["function"]["arguments"]), "id": tc["id"]}
                for tc in choice["tool_calls"]
            ]
        return msg

    # ── streaming ──────────────────────────────────────────────────────

    def stream(self, messages: list) -> Iterator[AIMessageChunk]:
        body = self._build_body(messages, stream=True)
        with httpx.Client(timeout=120) as client:
            with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                yield from self._parse_sse(resp.iter_lines())

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
        body = self._build_body(messages, stream=True)
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                async for chunk in self._parse_sse_async(resp.aiter_lines()):
                    yield chunk

    # ── SSE parsing ────────────────────────────────────────────────────

    def _parse_sse(self, lines) -> Iterator[AIMessageChunk]:
        usage = {}
        usage_final = {}
        yielded = False
        for line in lines:
            line = line.strip()
            if not line or line.startswith(":") or line == "data: [DONE]":
                continue
            if not line.startswith("data: "):
                continue
            chunk_data = json.loads(line[6:])
            if "usage" in chunk_data:
                u = chunk_data["usage"]
                usage = u
                if u.get("prompt_tokens", 0) > 0 or u.get("total_tokens", 0) > 0:
                    usage_final = u
            choices = chunk_data.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            msg = self._delta_to_chunk(delta)
            if msg:
                yield msg
                yielded = True
        if not yielded:
            yield AIMessageChunk(content="")
        self._last_usage = usage_final if usage_final else usage

    async def _parse_sse_async(self, lines) -> AsyncIterator[AIMessageChunk]:
        usage = {}
        usage_final = {}
        yielded = False
        async for line in lines:
            line = line.strip()
            if not line or line.startswith(":") or line == "data: [DONE]":
                continue
            if not line.startswith("data: "):
                continue
            chunk_data = json.loads(line[6:])
            if "usage" in chunk_data:
                u = chunk_data["usage"]
                usage = u
                if u.get("prompt_tokens", 0) > 0 or u.get("total_tokens", 0) > 0:
                    usage_final = u
            choices = chunk_data.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            msg = self._delta_to_chunk(delta)
            if msg:
                yield msg
                yielded = True
        if not yielded:
            yield AIMessageChunk(content="")
        self._last_usage = usage_final if usage_final else usage

    def _delta_to_chunk(self, delta: dict) -> Optional[AIMessageChunk]:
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
        return AIMessageChunk(**kw)

    # ── HTTP core ──────────────────────────────────────────────────────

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

    def _request(self, messages: list, stream: bool) -> dict:
        body = self._build_body(messages, stream)
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()

    async def _arequest(self, messages: list, stream: bool) -> dict:
        body = self._build_body(messages, stream)
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            )
        resp.raise_for_status()
        return resp.json()


# ── factory ──────────────────────────────────────────────────────────────

ENV_KEYS = {
    "OPENAI_API_KEY": "API key",
    "OPENAI_API_BASE": "API base URL (OpenAI-compatible)",
    "MODEL_NAME": "Model name (OpenAI-compatible)",
}


def get_llm(model: str | None = None, temperature: float = 0) -> LiteChatModel:
    import os
    from pathlib import Path
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    missing = [f"  {k}: {ENV_KEYS[k]}" for k in ENV_KEYS if k not in os.environ]
    if missing:
        print("=" * 60)
        print("  Missing required environment variables (create .env or export):")
        for line in missing:
            print(line)
        print("=" * 60)
        raise SystemExit(1)
    return LiteChatModel(
        model_name=model or os.environ["MODEL_NAME"],
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_API_BASE"],
        temperature=temperature,
    )
