"""核心消息类型与工具协议 — 替代 langchain_core。"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Union, get_type_hints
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
class UserMessage(BaseMessage):
    @property
    def type(self) -> str:
        return "user"


@dataclass
class AssistantMessage(BaseMessage):
    tool_calls: list[dict[str, Any]] | None = None
    usage_metadata: dict[str, Any] | None = None
    additional_kwargs: dict[str, Any] | None = None

    @property
    def type(self) -> str:
        return "assistant"


# 向后兼容别名



@dataclass
class AssistantMessageChunk(BaseMessage):
    tool_call_chunks: list[dict[str, Any]] | None = None
    usage_metadata: dict[str, Any] | None = None
    additional_kwargs: dict[str, Any] | None = None

    @property
    def type(self) -> str:
        return "assistant"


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

    def invoke(self, args: dict[str, Any]) -> str: ...


def _infer_schema(func: Callable[..., Any]) -> dict[str, Any]:
    """从函数的类型注解和 docstring 构建 JSON Schema（含参数描述）。"""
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
    """从 Google 风格 docstring 的 Args 节提取参数描述。"""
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
    """将 Python 类型映射为 JSON Schema 类型描述。"""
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
    """装饰器，将函数包装为 ToolInfo。"""
    def _wrap(f: Callable[..., Any]) -> ToolInfo:
        tname: str = name or f.__name__
        doc: str = (f.__doc__ or "").strip()
        tdesc: str = description or doc.split("\n")[0].strip() if doc else ""
        schema: dict[str, Any] = _infer_schema(f)
        info: dict[str, Any] = {
            "name": tname,
            "description": tdesc,
            "args_schema": schema,
            "func": f,
        }
        f._ahr_tool_name = tname  # type: ignore[attr-defined]
        f._ahr_tool_description = tdesc  # type: ignore[attr-defined]
        return ToolInfo(info)
    return _wrap(func) if func else _wrap


class ToolInfo:
    """轻量工具包装器，可在类型提示中替代 BaseTool。"""

    def __init__(self, info: dict[str, Any]) -> None:
        self._info: dict[str, Any] = info

    @property
    def name(self) -> str:
        return str(self._info["name"])

    @property
    def description(self) -> str:
        return str(self._info["description"])

    @property
    def args_schema(self) -> type:
        return dict

    def to_openai_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self._info["args_schema"],
            },
        }

    def invoke(self, args: dict[str, Any]) -> str:
        return str(self._info["func"](**args))

    def __call__(self, **kwargs: Any) -> str:
        """``callable(tool)`` 代理到 ``invoke()``。"""
        return self.invoke(kwargs)


def tool_from_info(info: dict[str, Any]) -> ToolInfo:
    """从包含 name/description/args_schema/func 的字典创建 ToolInfo。"""
    return ToolInfo(info)


# ── Event types ───────────────────────────────────────────


# 事件类型常量（替代魔术字符串）
CONTENT: str = "content"
REASONING: str = "reasoning"
TOOL_START: str = "tool_start"
TOOL_RESULT: str = "tool_result"
LLM_RESPONSE: str = "llm_response"
TURN_DONE: str = "turn_done"
DONE: str = "done"


@dataclass
class StreamEvent:
    """结构化流式事件。

    由 ``astream_events`` / ``Agent.stream()`` 产出。通过 ``.type`` 和 ``.data`` 访问::

        async for ev in agent.astream_events(task):
            if ev.type == content:
                text, full = ev.data
    """
    type: str = ""
    data: Any = None


# ── Stop token ─────────────────────────────────────────────


@dataclass
class StopToken:
    """线程安全的停止标记，替代模块级全局变量。"""
    _stopped: bool = field(default=False, repr=False)

    @property
    def is_set(self) -> bool:
        return self._stopped

    def stop(self) -> None:
        self._stopped = True


@dataclass
class AgentResult:
    """Agent invoke 的类型化返回值。"""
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
        """本次执行调用的工具列表。"""
        return list(self.tool_results)

    @property
    def tool_names(self) -> list[str]:
        """去重的工具名列表。"""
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
        """快捷访问 token 用量。"""
        return dict(self.usage)


__all__ = [
    "BaseMessage", "UserMessage", "AssistantMessage", "ToolMessage", "SystemMessage",
    "AssistantMessageChunk", "AgentResult",
    "tool", "ToolInfo", "tool_from_info", "StopToken",
    "StreamEvent",
    "CONTENT", "REASONING", "TOOL_START", "TOOL_RESULT",
    "LLM_RESPONSE", "TURN_DONE", "DONE",
]
