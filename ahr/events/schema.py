"""Event type definitions for Event Sourcing.

5 event types that fully capture Agent state transitions:
  session_init  → set system_prompt, tools, model
  user_message  → append HumanMessage
  llm_response  → append AIMessage (content + tool_calls + usage)
  tool_result   → append ToolMessage (content + name + tool_call_id)
  agent_done    → mark completion with aggregated stats

Each event carries (thread_id, seq) for per-thread identity
and event_version for forward compatibility.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime


_LOCAL_TZ = datetime.now().astimezone().tzinfo


def _now() -> str:
    return datetime.now(_LOCAL_TZ).isoformat()


@dataclass
class Event:
    type: str = ""
    thread_id: str = "main"
    seq: int = 0
    ts: str = ""
    event_version: int = 1

    def __post_init__(self):
        if not self.ts:
            self.ts = _now()

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if v is not None}
        if "event_version" in d:
            d["event_version"] = d.pop("event_version")
        return d

    def to_jsonl(self) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


@dataclass
class SessionInit(Event):
    type: str = "session_init"
    system_prompt: str = ""
    tools: list[str] = field(default_factory=list)
    model: str = ""


@dataclass
class UserMessage(Event):
    type: str = "user_message"
    content: str = ""


@dataclass
class LLMResponse(Event):
    type: str = "llm_response"
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    model: str = ""
    duration_ms: float = 0.0


@dataclass
class ToolResult(Event):
    type: str = "tool_result"
    content: str = ""
    tool: str = ""
    tool_call_id: str = ""
    success: bool = True
    duration_ms: float = 0.0


@dataclass
class AgentDone(Event):
    type: str = "agent_done"
    steps: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    errors: list[str] = field(default_factory=list)
