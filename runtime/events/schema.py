"""事件溯源的事件类型定义。

5 种事件类型，完整捕获 Agent 状态转移：
  session_init  → 设置 system_prompt、tools、model
  user_message  → 追加 UserMessage
  llm_response  → 追加 AssistantMessage（content + tool_calls + usage）
  tool_result   → 追加 ToolMessage（content + name + tool_call_id）
  agent_done    → 用聚合统计标记完成

每个事件携带 (thread_id, seq) 用于每线程的身份标识，
以及 run meta 中的 event_version 用于前向兼容。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any


_LOCAL_TZ = datetime.now().astimezone().tzinfo


def _now() -> str:
    """返回当前时间的 ISO 格式字符串，包含时区信息。"""
    return datetime.now(_LOCAL_TZ).isoformat()


@dataclass
class Event:
    """事件基类，包含类型、线程 ID、序号和时间戳。"""
    type: str = ""
    thread_id: str = "main"
    seq: int = 0
    ts: str = ""

    def __post_init__(self) -> None:
        if not self.ts:
            self.ts = _now()

    def to_dict(self) -> dict[str, Any]:
        """将事件转为字典，排除 None 和空字符串字段。"""
        return {k: v for k, v in asdict(self).items() if v is not None and v != ""}

    def to_jsonl(self) -> str:
        """将事件序列化为 JSONL 格式字符串。"""
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


@dataclass
class SessionInit(Event):
    """会话初始化事件：记录 system_prompt、工具列表和模型名。"""
    type: str = "session_init"
    system_prompt: str = ""
    tools: list[str] = field(default_factory=list)
    model: str = ""


@dataclass
class UserMessage(Event):
    """用户消息事件：记录用户输入内容。"""
    type: str = "user_message"
    content: str = ""


@dataclass
class LLMResponse(Event):
    """LLM 响应事件：记录生成内容、推理过程、工具调用、用量、耗时和费用。"""
    type: str = "llm_response"
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    generation_id: str = ""
    duration_ms: float = 0.0
    ttft_ms: float = 0.0
    tps: float = 0.0
    cache_rate: float = 0.0
    cost: float = 0.0


@dataclass
class ToolResult(Event):
    """工具执行结果事件：记录工具输出、名称、调用 ID、成功状态和耗时。"""
    type: str = "tool_result"
    content: str = ""
    tool: str = ""
    tool_call_id: str = ""
    success: bool = True
    duration_ms: float = 0.0


@dataclass
class AgentDone(Event):
    """Agent 完成事件：记录该 thread 的 token 用量、耗时、工具调用等。"""
    type: str = "agent_done"
    events: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_rate: float = 0.0
    cost: float = 0.0
    total_duration_ms: float = 0.0
    errors: list[str] = field(default_factory=list)
