"""核心消息类型与工具协议 — 替代 langchain_core。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Union, get_type_hints
import inspect
import re


# ── 消息类型 ─────────────────────────────────────────────────────────────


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
    """最简工具协议 — 仅含 name、description、args_schema 和 invoke。"""
    name: str
    description: str
    args_schema: type

    def invoke(self, args: dict) -> str: ...


def _infer_schema(func: Callable) -> dict:
    """从函数的类型注解和 docstring 构建 JSON Schema（含参数描述）。"""
    hints = get_type_hints(func)
    sig = inspect.signature(func)
    props = {}
    required = []
    param_descs = _parse_param_descriptions(func.__doc__ or "")
    for name, param in sig.parameters.items():
        if name == "return":
            continue
        ptype = hints.get(name, str)
        js_type = _pytype_to_jsonschema(ptype)
        if name in param_descs:
            js_type["description"] = param_descs[name]
        elif param.default is not None and isinstance(param.default, str):
            js_type["description"] = param.default
        props[name] = js_type
        if param.default is inspect.Parameter.empty:
            required.append(name)
    schema = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


def _parse_param_descriptions(doc: str) -> dict[str, str]:
    """从 Google 风格 docstring 的 Args 节提取参数描述。"""
    match = re.search(r"Args:\n(.*?)(?:\n\S|$)", doc, re.DOTALL)
    if not match:
        return {}
    block = match.group(1)
    descs: dict[str, str] = {}
    for line in block.split("\n"):
        m = re.match(r"\s*(\w+)\s*\(?\w*\)?\s*:\s*(.+)", line)
        if m:
            descs[m.group(1)] = m.group(2).strip()
    return descs


def _pytype_to_jsonschema(t: type) -> dict:
    # 处理 Optional[X] → Union[X, None]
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


def tool(func: Callable = None, *, name: str = None, description: str = None):
    """装饰器，将函数包装为 ToolInfo。"""
    def _wrap(f: Callable):
        tname = name or f.__name__
        doc = (f.__doc__ or "").strip()
        tdesc = description or doc.split("\n")[0].strip() if doc else ""
        schema = _infer_schema(f)
        info = {
            "name": tname,
            "description": tdesc,
            "args_schema": schema,
            "func": f,
        }
        f._ahr_tool_name = tname
        f._ahr_tool_description = tdesc
        return ToolInfo(info)
    return _wrap(func) if func else _wrap


class ToolInfo:
    """轻量工具包装器，可在类型提示中替代 BaseTool。"""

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
    """从包含 name/description/args_schema/func 的字典创建 ToolInfo。"""
    return ToolInfo(info)


# ── Stop token ─────────────────────────────────────────────


from dataclasses import dataclass, field


@dataclass
class StopToken:
    """线程安全的停止标记，替代模块级全局变量。"""
    _stopped: bool = field(default=False, repr=False)

    @property
    def is_set(self) -> bool:
        return self._stopped

    def stop(self):
        self._stopped = True


__all__ = [
    "BaseMessage", "HumanMessage", "AIMessage", "ToolMessage", "SystemMessage",
    "AIMessageChunk", "tool", "ToolInfo", "tool_from_info", "StopToken",
]
