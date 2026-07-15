"""ChatModel — 独立 OpenAI 兼容的 LLM 客户端。

基于 httpx 直接实现，零 LangChain/LangGraph 依赖。
支持流式、工具调用、推理 token 提取。
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Iterator, Optional

import httpx

from runtime.core.types import (
    AIMessage, AIMessageChunk,
)


ROLE_MAP = {
    "human": "user", "ai": "assistant", "system": "system",
    "tool": "tool", "user": "user", "assistant": "assistant",
}


def _to_openai_schema(tool: Any) -> dict:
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


class ChatModel:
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

    def with_tools(self, tools: list) -> ChatModel:
        """返回绑定工具集的新实例，不修改原实例。"""
        new = ChatModel.__new__(ChatModel)
        new.__dict__.update(self.__dict__)
        new._tools = [_to_openai_schema(t) for t in tools]
        return new

    # ── 非流式 ────────────────────────────────────────────────────

    @staticmethod
    def _parse_response(resp: dict) -> AIMessage:
        """从 API 响应中提取消息、工具调用和用量。"""
        choice = resp["choices"][0]["message"]
        msg = AIMessage(content=choice.get("content", "") or "")
        msg.usage_metadata = dict(resp.get("usage", {}))
        if choice.get("tool_calls"):
            msg.tool_calls = [
                {"name": tc["function"]["name"], "args": json.loads(tc["function"]["arguments"]), "id": tc["id"]}
                for tc in choice["tool_calls"]
            ]
        return msg

    def invoke(self, messages: list) -> AIMessage:
        """同步非流式调用。"""
        resp: dict = self._request(messages, stream=False)
        self._last_usage = resp.get("usage", {})
        self._last_timing["generation_id"] = resp.get("generation_id", "") or resp.get("id", "")
        return self._parse_response(resp)

    async def ainvoke(self, messages: list) -> AIMessage:
        """异步非流式调用。"""
        resp: dict = await self._arequest(messages, stream=False)
        self._last_usage = resp.get("usage", {})
        self._last_timing["generation_id"] = resp.get("generation_id", "") or resp.get("id", "")
        return self._parse_response(resp)

    # ── 流式 ──────────────────────────────────────────────────────────

    def stream(self, messages: list) -> Iterator[AIMessageChunk]:
        """同步流式调用 LLM，逐 chunk 产出。"""
        import time
        req_start: float = time.monotonic()
        body: dict = self._build_body(messages, stream=True)
        with httpx.Client(timeout=120) as client:
            with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                yield from self._parse_sse(resp.iter_lines(), req_start)

    async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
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

    @staticmethod
    def _parse_sse_lines(lines: Iterator[bytes | str]) -> list[dict]:
        """纯函数解析 SSE 行序列，返回原始 JSON chunk 列表。"""
        chunks: list[dict] = []
        for line in lines:
            if not line:
                continue
            decoded: str = line.decode() if isinstance(line, bytes) else line
            decoded = decoded.strip()
            if not decoded or decoded.startswith(":") or decoded == "data: [DONE]":
                continue
            if not decoded.startswith("data: "):
                continue
            try:
                chunks.append(json.loads(decoded[6:]))
            except json.JSONDecodeError:
                pass
        return chunks

    def _parse_sse(self, lines: Iterator[bytes | str], req_start: float | None = None) -> Iterator[AIMessageChunk]:
        """解析 SSE 行流，产出消息块并记录用量。"""
        chunks: list[dict] = self._parse_sse_lines(list(lines))
        return self._process_sse_chunks(chunks, req_start)

    async def _parse_sse_async(self, lines: AsyncIterator[bytes | str], req_start: float | None = None) -> AsyncIterator[AIMessageChunk]:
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
            msg: Optional[AIMessageChunk] = self._delta_to_chunk(delta)
            if msg:
                now: float = time.monotonic()
                if first_token_time is None:
                    first_token_time = now
                total_chars += len(msg.content or "")
                yield msg
                yielded = True
        if not yielded:
            yield AIMessageChunk(content="")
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

    def _process_sse_chunks(self, chunks: list[dict], req_start: float | None = None) -> Iterator[AIMessageChunk]:
        """处理原始 SSE JSON chunks，产出消息块并记录用量和耗时。"""
        import time
        if req_start is None:
            req_start = time.monotonic()
        first_token_time: float | None = None
        total_chars: int = 0
        usage: dict = {}
        usage_final: dict = {}
        yielded: bool = False
        gen_id: str = ""
        for chunk_data in chunks:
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
            msg: Optional[AIMessageChunk] = self._delta_to_chunk(delta)
            if msg:
                now: float = time.monotonic()
                if first_token_time is None:
                    first_token_time = now
                total_chars += len(msg.content or "")
                yield msg
                yielded = True
        if not yielded:
            yield AIMessageChunk(content="")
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

    def _delta_to_chunk(self, delta: dict) -> Optional[AIMessageChunk]:
        """将 SSE delta 转为 AIMessageChunk。"""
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

    def _request(self, messages: list, stream: bool) -> dict:
        """同步发送 HTTP 请求到 OpenAI 兼容 API。"""
        body: dict = self._build_body(messages, stream)
        resp: httpx.Response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()

    async def _arequest(self, messages: list, stream: bool) -> dict:
        """异步发送 HTTP 请求到 OpenAI 兼容 API。"""
        body: dict = self._build_body(messages, stream)
        async with httpx.AsyncClient(timeout=120) as client:
            resp: httpx.Response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            )
        resp.raise_for_status()
        return resp.json()


# ── 工厂函数 ──────────────────────────────────────────────────────────────

ENV_KEYS = {
    "OPENAI_API_KEY": "API key",
    "OPENAI_API_BASE": "API base URL (OpenAI-compatible)",
    "MODEL_NAME": "Model name (OpenAI-compatible)",
}


def get_llm(model: str | None = None, temperature: float = 0) -> ChatModel:
    """从环境变量构建 ChatModel 实例。自动加载 .env 文件。"""
    import os
    from pathlib import Path

    # Search for .env: cwd → project root → upward
    env_path: Path | None = None
    _root: Path = Path(__file__).resolve().parent.parent.parent  # ahr/ project root
    for candidate in [Path.cwd() / ".env", _root / ".env"]:
        if candidate.exists():
            env_path = candidate
            break
    if env_path is None:
        env_path = _root / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line: str = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k: str
            v: str
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    missing: list[str] = [f"  {k}: {ENV_KEYS[k]}" for k in ENV_KEYS if k not in os.environ]
    if missing:
        print("=" * 60)
        print("  Missing required environment variables (create .env or export):")
        for line in missing:
            print(line)
        print("=" * 60)
        raise SystemExit(1)
    return ChatModel(
        model_name=model or os.environ["MODEL_NAME"],
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_API_BASE"],
        temperature=temperature,
    )
