"""LiteChatModel — 轻量 OpenAI-compatible LLM client.

Replaces langchain_openai.ChatOpenAI to avoid importing the heavy openai SDK
(2000+ Pydantic type stubs, ~580ms cold import).

Inherits from langchain_core.language_models.BaseChatModel so LangGraph works
seamlessly. Uses httpx for HTTP transport.
"""

import json
import time
from typing import Any, Iterator, Optional

import httpx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


ROLE_MAP = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
    "user": "user",
    "assistant": "assistant",
}


def _tool_to_openai(tool) -> dict:
    """Convert a LangChain BaseTool to OpenAI tool format."""
    schema = tool.args_schema.schema() if hasattr(tool, "args_schema") and tool.args_schema else {}
    # Remove Pydantic-specific fields that OpenAI doesn't understand
    params = {"type": "object", "properties": schema.get("properties", {}), "required": schema.get("required", [])}
    if "description" in schema and schema["description"]:
        params["description"] = schema["description"]
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": params,
        },
    }


def _messages_to_openai(messages: list) -> list[dict]:
    """Convert LangChain messages to OpenAI API format."""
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
                {"id": tc.get("id", ""), "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args", {}))}}
                for tc in m.tool_calls
            ]
        if role == "tool":
            d["tool_call_id"] = getattr(m, "tool_call_id", "")
            d["name"] = getattr(m, "name", "")
        result.append(d)
    return result


class LiteChatModel(BaseChatModel):
    """OpenAI-compatible chat model using httpx (no openai SDK import)."""

    model_name: str = ""
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0
    _tools: Optional[list[dict]] = None
    _last_usage: dict = {}  # Captured from the most recent API response

    def __init__(self, model_name: str = "", api_key: str = "", base_url: str = "", temperature: float = 0):
        super().__init__(model_name=model_name, api_key=api_key, base_url=base_url, temperature=temperature)
        object.__setattr__(self, "_tools", None)
        object.__setattr__(self, "_last_usage", {})
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self._tools: Optional[list[dict]] = None

    def bind_tools(self, tools: list) -> "LiteChatModel":
        schemas = [_tool_to_openai(t) for t in tools]
        object.__setattr__(self, "_tools", schemas)
        return self

    @property
    def _llm_type(self) -> str:
        return "lite-chat-model"

    # ── non-streaming (used by invoke / ainvoke) ──────────────────────

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        resp = self._request(messages, stream=False)
        usage = resp.get("usage", {})
        object.__setattr__(self, "_last_usage", usage)
        choice = resp["choices"][0]["message"]
        msg = AIMessage(
            content=choice.get("content", "") or "",
            usage_metadata={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            } if usage else {},
            additional_kwargs={"_usage_full": usage} if usage else {},
        )
        if choice.get("tool_calls"):
            msg.tool_calls = [
                {"name": tc["function"]["name"], "args": json.loads(tc["function"]["arguments"]), "id": tc["id"]}
                for tc in choice["tool_calls"]
            ]
        gen = ChatGeneration(message=msg)
        return ChatResult(generations=[gen], llm_output={"usage": usage} if usage else {})

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        resp = await self._arequest(messages, stream=False)
        usage = resp.get("usage", {})
        object.__setattr__(self, "_last_usage", usage)
        choice = resp["choices"][0]["message"]
        msg = AIMessage(
            content=choice.get("content", "") or "",
            usage_metadata={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            } if usage else {},
            additional_kwargs={"_usage_full": usage} if usage else {},
        )
        if choice.get("tool_calls"):
            msg.tool_calls = [
                {"name": tc["function"]["name"], "args": json.loads(tc["function"]["arguments"]), "id": tc["id"]}
                for tc in choice["tool_calls"]
            ]
        gen = ChatGeneration(message=msg)
        return ChatResult(generations=[gen], llm_output={"usage": usage} if usage else {})

    # ── streaming (used by astream / astream_events) ──────────────────

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        body = self._build_body(messages, stream=True)
        captured_usage = {}
        captured_usage_final = {}
        yielded = False
        with httpx.Client(timeout=120) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                for line in resp.iter_lines():
                    line = line.strip()
                    if not line or line.startswith(":") or line == "data: [DONE]":
                        continue
                    if not line.startswith("data: "):
                        continue
                    chunk_data = json.loads(line[6:])
                    if "usage" in chunk_data:
                        u = chunk_data["usage"]
                        captured_usage = u
                        if u.get("prompt_tokens", 0) > 0 or u.get("total_tokens", 0) > 0:
                            captured_usage_final = u

                    choices = chunk_data.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "") or ""
                    reasoning = delta.get("reasoning", "") or ""
                    finish_reason = choices[0].get("finish_reason", None)
                    tool_call_chunks = []
                    for tc in delta.get("tool_calls", []):
                        tool_call_chunks.append({
                            "name": tc.get("function", {}).get("name", ""),
                            "args": tc.get("function", {}).get("arguments", ""),
                            "id": tc.get("id", ""),
                            "index": tc.get("index", 0),
                        })

                    kw = {"content": content, "tool_call_chunks": tool_call_chunks}
                    if reasoning:
                        kw.setdefault("additional_kwargs", {})["reasoning"] = reasoning
                    usage_to_attach = captured_usage_final if captured_usage_final else captured_usage
                    if usage_to_attach.get("prompt_tokens", 0) > 0 or usage_to_attach.get("total_tokens", 0) > 0:
                        kw["usage_metadata"] = {
                            "input_tokens": usage_to_attach.get("prompt_tokens", 0),
                            "output_tokens": usage_to_attach.get("completion_tokens", 0),
                            "total_tokens": usage_to_attach.get("total_tokens", 0),
                        }

                    msg = AIMessageChunk(**kw)
                    yield ChatGenerationChunk(message=msg)
                    yielded = True
        if not yielded:
            yield ChatGenerationChunk(message=AIMessageChunk(content=""))
        object.__setattr__(self, "_last_usage", captured_usage_final if captured_usage_final else captured_usage)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ):
        captured_usage = {}
        captured_usage_final = {}
        yielded = False
        async for chunk_data in self._astream_request(messages):
            # Capture usage from any chunk; track the most recent non-zero one
            if "usage" in chunk_data:
                u = chunk_data["usage"]
                captured_usage = u
                if u.get("prompt_tokens", 0) > 0 or u.get("total_tokens", 0) > 0:
                    captured_usage_final = u

            choices = chunk_data.get("choices", [])
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            content = delta.get("content", "") or ""
            reasoning = delta.get("reasoning", "") or ""
            finish_reason = choices[0].get("finish_reason", None)
            tool_call_chunks = []
            for tc in delta.get("tool_calls", []):
                tool_call_chunks.append({
                    "name": tc.get("function", {}).get("name", ""),
                    "args": tc.get("function", {}).get("arguments", ""),
                    "id": tc.get("id", ""),
                    "index": tc.get("index", 0),
                })

            kwargs = {"content": content, "tool_call_chunks": tool_call_chunks}
            if reasoning:
                kwargs.setdefault("additional_kwargs", {})["reasoning"] = reasoning
            # Attach usage on the last chunk (when we have non-zero usage data)
            # Some providers send it with finish_reason, others on any chunk with real tokens
            usage_to_attach = captured_usage_final if captured_usage_final else captured_usage
            if usage_to_attach.get("prompt_tokens", 0) > 0 or usage_to_attach.get("total_tokens", 0) > 0:
                kwargs["usage_metadata"] = {
                    "input_tokens": usage_to_attach.get("prompt_tokens", 0),
                    "output_tokens": usage_to_attach.get("completion_tokens", 0),
                    "total_tokens": usage_to_attach.get("total_tokens", 0),
                }

            msg = AIMessageChunk(**kwargs)
            yield ChatGenerationChunk(message=msg)
            yielded = True

        # If we never attached usage but have final data, yield one more chunk
        if not yielded and captured_usage_final:
            u = captured_usage_final
            msg = AIMessageChunk(content="", usage_metadata={
                "input_tokens": u.get("prompt_tokens", 0),
                "output_tokens": u.get("completion_tokens", 0),
                "total_tokens": u.get("total_tokens", 0),
            })
            yield ChatGenerationChunk(message=msg)
        elif not yielded:
            yield ChatGenerationChunk(message=AIMessageChunk(content=""))
        # Store last usage for external access
        object.__setattr__(self, "_last_usage", captured_usage_final if captured_usage_final else captured_usage)

    # ── HTTP core ─────────────────────────────────────────────────────

    def _build_body(self, messages: list, stream: bool) -> dict:
        body = {
            "model": self.model_name,
            "messages": _messages_to_openai(messages),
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

    def _stream_request(self, messages: list) -> list[dict]:
        body = self._build_body(messages, stream=True)
        chunks = []
        with httpx.Client(timeout=120) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                for line in resp.iter_lines():
                    line = line.strip()
                    if not line or line.startswith(":") or line == "data: [DONE]":
                        continue
                    if line.startswith("data: "):
                        chunks.append(json.loads(line[6:]))
        return chunks

    async def _astream_request(self, messages: list):
        body = self._build_body(messages, stream=True)
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
            ) as resp:
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or line.startswith(":") or line == "data: [DONE]":
                        continue
                    if line.startswith("data: "):
                        yield json.loads(line[6:])


# ── factory ──────────────────────────────────────────────────────────

ENV_KEYS = {
    "OPENAI_API_KEY": "API key",
    "OPENAI_API_BASE": "API base URL (OpenAI-compatible)",
    "MODEL_NAME": "Model name (OpenAI-compatible)",
}


def get_llm(model: str | None = None, temperature: float = 0) -> LiteChatModel:
    """Build a LiteChatModel from environment variables."""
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
        print()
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
