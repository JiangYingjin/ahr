"""Core message types and tool protocol — replaces langchain_core."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Union, get_type_hints
import inspect


# ── Message types ──────────────────────────────────────────────────────


@dataclass
class BaseMessage:
    content: str = ""

    @property
    def type(self) -> str:
        ...


@dataclass
class HumanMessage(BaseMessage):
    @property
    def type(self) -> str:
        return "human"


@dataclass
class AIMessage(BaseMessage):
    tool_calls: list[dict] | None = None
    usage_metadata: dict | None = None
    additional_kwargs: dict | None = None

    @property
    def type(self) -> str:
        return "ai"


@dataclass
class AIMessageChunk(BaseMessage):
    tool_call_chunks: list[dict] | None = None
    usage_metadata: dict | None = None
    additional_kwargs: dict | None = None

    @property
    def type(self) -> str:
        return "ai"


@dataclass
class ToolMessage(BaseMessage):
    tool_call_id: str = ""
    name: str = ""

    @property
    def type(self) -> str:
        return "tool"


@dataclass
class SystemMessage(BaseMessage):
    @property
    def type(self) -> str:
        return "system"


# ── Tool protocol ──────────────────────────────────────────────────────


class BaseTool(Protocol):
    """Minimal tool protocol — just name, description, args_schema, and invoke."""
    name: str
    description: str
    args_schema: type

    def invoke(self, args: dict) -> str: ...


def _infer_schema(func: Callable) -> dict:
    """Build a JSON Schema from a function's type hints."""
    hints = get_type_hints(func)
    sig = inspect.signature(func)
    props = {}
    required = []
    for name, param in sig.parameters.items():
        if name == "return":
            continue
        ptype = hints.get(name, str)
        js_type = _pytype_to_jsonschema(ptype)
        props[name] = js_type
        if param.default is inspect.Parameter.empty:
            required.append(name)
        elif param.default is not None and isinstance(param.default, str):
            props[name]["description"] = param.default
    schema = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


def _pytype_to_jsonschema(t: type) -> dict:
    # Handle Optional[X] → Union[X, None]
    origin = getattr(t, "__origin__", None)
    if origin is Union:
        args = getattr(t, "__args__", [])
        non_none = [a for a in args if a is not type(None)]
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
        item_type = getattr(t, "__args__", [str])[0]
        return {"type": "array", "items": _pytype_to_jsonschema(item_type)}
    return {"type": "string"}


_TOOL_REGISTRY: dict[str, dict] = {}


def tool(func: Callable = None, *, name: str = None, description: str = None):
    """Decorator that wraps a function into a ToolInfo."""
    def _wrap(f: Callable):
        tname = name or f.__name__
        tdesc = description or (f.__doc__ or "").strip()
        schema = _infer_schema(f)
        info = {
            "name": tname,
            "description": tdesc,
            "args_schema": schema,
            "func": f,
        }
        _TOOL_REGISTRY[tname] = info
        return ToolInfo(info)
    return _wrap(func) if func else _wrap


class ToolInfo:
    """Lightweight tool wrapper, substitutable for BaseTool in type hints."""

    def __init__(self, info: dict):
        self._info = info

    @property
    def name(self) -> str:
        return self._info["name"]

    @property
    def description(self) -> str:
        return self._info["description"]

    @property
    def args_schema(self) -> type:
        return dict

    def to_openai_spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self._info["args_schema"],
            },
        }

    def invoke(self, args: dict) -> str:
        return str(self._info["func"](**args))


def tool_from_info(info: dict) -> ToolInfo:
    """Create a ToolInfo from a dict with name/description/args_schema/func."""
    _TOOL_REGISTRY[info["name"]] = info
    return ToolInfo(info)


# ── Helpers ──────────────────────────────────────────────────────────────


def messages_to_openai(messages: list[BaseMessage]) -> list[dict]:
    result = []
    for m in messages:
        d = {"role": m.type, "content": m.content}
        if isinstance(m, AIMessage) and m.tool_calls:
            d["tool_calls"] = [
                {"type": "function", "function": {"name": tc["name"], "arguments": str(tc.get("args", {}))}, "id": tc["id"]}
                for tc in m.tool_calls
            ]
        if isinstance(m, ToolMessage):
            d["tool_call_id"] = m.tool_call_id
            d["name"] = m.name
        if isinstance(m, SystemMessage):
            d["role"] = "system"
        result.append(d)
    return result
