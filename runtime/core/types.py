"""核心消息类型与工具协议 — 替代 langchain_core。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Union, get_type_hints
import inspect
import re


# ── 消息类型 ─────────────────────────────────────────────

class MessageType:
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM = "system"


@dataclass
class BaseMessage:
    content: str = ""

    @property
    def type(self) -> str: ...


@dataclass
class UserMessage(BaseMessage):
    @property
    def type(self) -> str:
        return MessageType.USER


@dataclass
class AssistantMessage(BaseMessage):
    tool_calls: list[ToolCall] | None = None
    usage_metadata: dict[str, Any] | None = None
    additional_kwargs: dict[str, Any] | None = None

    @property
    def type(self) -> str:
        return MessageType.ASSISTANT


@dataclass
class AssistantMessageChunk(BaseMessage):
    tool_call_chunks: list[dict[str, Any]] | None = None
    usage_metadata: dict[str, Any] | None = None
    additional_kwargs: dict[str, Any] | None = None

    @property
    def type(self) -> str:
        return MessageType.ASSISTANT


@dataclass
class ToolMessage(BaseMessage):
    tool_call_id: str = ""
    name: str = ""

    @property
    def type(self) -> str:
        return MessageType.TOOL


@dataclass
class SystemMessage(BaseMessage):
    @property
    def type(self) -> str:
        return MessageType.SYSTEM


# ── ToolCall — 结构化工具调用 ────────────────────────────


@dataclass
class ToolCall:
    name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    id: str = ""


# ── Tool protocol ─────────────────────────────────────────


class BaseTool(Protocol):
    name: str
    description: str
    args_schema: type

    def invoke(self, args: dict[str, Any]) -> str: ...


def _infer_schema(func: Callable[..., Any]) -> dict[str, Any]:
    hints: dict[str, Any] = get_type_hints(func)
    sig: inspect.Signature = inspect.signature(func)
    props: dict[str, Any] = {}
    required: list[str] = []
    param_descs: dict[str, str] = _parse_param_descriptions(func.__doc__ or "")
    for name, param in sig.parameters.items():
        if name == "return":
            continue
        ptype: type = hints.get(name, str)
        js_type: dict[str, Any] = _pytype_to_jsonschema(ptype)
        if name in param_descs:
            js_type["description"] = param_descs[name]
        elif param.default is not None and isinstance(param.default, str):
            js_type["description"] = param.default
        props[name] = js_type
        if param.default is inspect.Parameter.empty:
            required.append(name)
    schema: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


def _parse_param_descriptions(doc: str) -> dict[str, str]:
    match: re.Match[str] | None = re.search(r"(?:Args|参数):\n(.*?)(?:\n\S|$)", doc, re.DOTALL)
    if not match:
        return {}
    block: str = match.group(1)
    descs: dict[str, str] = {}
    for line in block.split("\n"):
        m: re.Match[str] | None = re.match(r"\s*(\w+)\s*\(?\w*\)?\s*:\s*(.+)", line)
        if m:
            descs[m.group(1)] = m.group(2).strip()
    return descs


def _pytype_to_jsonschema(t: type) -> dict[str, Any]:
    origin: Any = getattr(t, "__origin__", None)
    if origin is Union:
        args: tuple[Any, ...] = getattr(t, "__args__", ())
        non_none: list[Any] = [a for a in args if a is not type(None)]
        if non_none:
            return _pytype_to_jsonschema(non_none[0])
    if t is str:
        return {"type": "string"}
    if t is int:
        return {"type": "integer"}
    if t is float:
        return {"type": "number"}
    if t is bool:
        return {"type": "boolean"}
    if origin is list:
        item_type: Any = getattr(t, "__args__", (str,))[0]
        return {"type": "array", "items": _pytype_to_jsonschema(item_type)}
    return {"type": "string"}


def tool(func: Callable[..., Any] | None = None, *,
         name: str | None = None, description: str | None = None) -> ToolInfo | Callable[..., ToolInfo]:
    def _wrap(f: Callable[..., Any]) -> ToolInfo:
        tname: str = name or f.__name__
        doc: str = (f.__doc__ or "").strip()
        tdesc: str = description or doc.split("\n")[0].strip() if doc else ""
        schema: dict[str, Any] = _infer_schema(f)
        f._ahr_tool_name = tname
        f._ahr_tool_description = tdesc
        return ToolInfo(name=tname, description=tdesc, args_schema=schema, func=f)
    return _wrap(func) if func else _wrap


@dataclass
class ToolInfo:
    name: str = ""
    description: str = ""
    args_schema: dict[str, Any] = field(default_factory=dict)
    func: Callable[..., Any] = field(default=lambda: lambda **k: "")

    def to_openai_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema,
            },
        }

    def invoke(self, args: dict[str, Any]) -> str:
        return str(self.func(**args))

    def __call__(self, **kwargs: Any) -> str:
        return self.invoke(kwargs)


def tool_from_info(info: dict[str, Any]) -> ToolInfo:
    return ToolInfo(
        name=info["name"],
        description=info.get("description", ""),
        args_schema=info.get("args_schema", {"type": "object", "properties": {}}),
        func=info["func"],
    )


# ── StreamEvent — 流式事件（保持简单，后续可加 discriminated union） ──


CONTENT: str = "content"
REASONING: str = "reasoning"
TOOL_START: str = "tool_start"
TOOL_RESULT: str = "tool_result"
LLM_RESPONSE: str = "llm_response"
TURN_DONE: str = "turn_done"
DONE: str = "done"


@dataclass
class StreamEvent:
    type: str = ""
    data: Any = None


# ── Stop token ─────────────────────────────────────────────


@dataclass
class StopToken:
    _stopped: bool = field(default=False, repr=False)

    @property
    def is_set(self) -> bool:
        return self._stopped

    def stop(self) -> None:
        self._stopped = True


# ── AgentResult ──────────────────────────────────────────────


@dataclass
class AgentResult:
    output: str = ""
    llm_calls: int = 0
    total_tokens: int = 0
    tool_results: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    duration_ms: float = 0.0
    prompt: str = ""
    thread_id: str = "main"

    @property
    def tools(self) -> list[dict]:
        return list(self.tool_results)

    @property
    def tool_names(self) -> list[str]:
        seen: set[str] = set()
        names: list[str] = []
        for t in self.tool_results:
            n = t.get("tool", "")
            if n and n not in seen:
                seen.add(n)
                names.append(n)
        return names

    @property
    def token_usage(self) -> dict:
        return dict(self.usage)

    @classmethod
    def from_meta(cls, meta: dict) -> AgentResult:
        return cls(
            output=meta.get("last_output", ""),
            llm_calls=meta.get("_llm_calls", 0),
            total_tokens=meta.get("prompt_tokens", 0) + meta.get("completion_tokens", 0),
            tool_results=meta.get("tool_log", []),
            errors=meta.get("errors", []),
            usage={k: meta.get(k, 0) for k in (
                "prompt_tokens", "completion_tokens", "input_tokens",
                "cache_read_tokens", "cost",
            )},
            duration_ms=meta.get("total_duration_ms", 0.0),
        )


__all__ = [
    "MessageType",
    "BaseMessage", "UserMessage", "AssistantMessage", "ToolMessage", "SystemMessage",
    "AssistantMessageChunk", "AgentResult", "ToolCall",
    "tool", "ToolInfo", "tool_from_info", "StopToken",
    "StreamEvent",
    "CONTENT", "REASONING", "TOOL_START", "TOOL_RESULT",
    "LLM_RESPONSE", "TURN_DONE", "DONE",
]
