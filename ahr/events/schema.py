"""Event type definitions for ahr JSONL event logging."""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional
import uuid


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class TraceEvent:
    session_id: str = ""
    trace_id: str = ""
    parent_id: Optional[str] = None
    agent: str = "main"
    run: int = 0
    ts: str = ""

    def __post_init__(self):
        if not self.ts:
            self.ts = _now()
        if not self.session_id:
            self.session_id = _new_id()
        if not self.trace_id:
            self.trace_id = _new_id()

    def to_dict(self) -> dict:
        return asdict(self)

    def to_jsonl(self) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


# ── Agent lifecycle ──────────────────────────────────────────

@dataclass
class AgentStart(TraceEvent):
    type: str = "agent_start"
    prompt: str = ""
    tools: list[str] = field(default_factory=list)
    model: str = ""


@dataclass
class AgentComplete(TraceEvent):
    type: str = "agent_complete"
    duration_ms: float = 0.0
    steps: int = 0
    success: bool = True
    output_preview: str = ""


@dataclass
class AgentError(TraceEvent):
    type: str = "agent_error"
    error: str = ""
    step: int = 0


# ── LLM calls ────────────────────────────────────────────────

@dataclass
class LLMResponse(TraceEvent):
    type: str = "llm_response"
    content: str = ""
    model: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_create_tokens: int = 0
    cost: float = 0.0
    duration_ms: float = 0.0


# ── Tool calls ───────────────────────────────────────────────

@dataclass
class ToolCall(TraceEvent):
    type: str = "tool_call"
    tool: str = ""
    args: dict = field(default_factory=dict)
    tool_id: str = ""


@dataclass
class ToolResult(TraceEvent):
    type: str = "tool_result"
    tool: str = ""
    truncated: bool = False
    chars: int = 0
    duration_ms: float = 0.0
    success: bool = True


@dataclass
class ToolError(TraceEvent):
    type: str = "tool_error"
    tool: str = ""
    error: str = ""
    retry: int = 0


# ── Context management ───────────────────────────────────────

@dataclass
class ContextTrim(TraceEvent):
    type: str = "context_trim"
    strategy: str = ""
    before_tokens: int = 0
    after_tokens: int = 0


# ── Sub-agent orchestration ──────────────────────────────────

@dataclass
class SubagentFork(TraceEvent):
    type: str = "subagent_fork"
    child_agent: str = ""
    parent_agent: str = ""
    task: str = ""


@dataclass
class SubagentJoin(TraceEvent):
    type: str = "subagent_join"
    child_agent: str = ""
    parent_agent: str = ""
    result_preview: str = ""
    success: bool = True


@dataclass
class SubagentDelegate(TraceEvent):
    type: str = "subagent_delegate"
    from_agent: str = ""
    to_agent: str = ""
    round: int = 0
    message_preview: str = ""


# ── built-in runner event (for non-streaming invoke) ─────────

@dataclass
class RunnerEvent(TraceEvent):
    type: str = "runner_event"
    event_type: str = ""
    data: str = ""
    step: int = 0
    tokens: int = 0
    duration_ms: float = 0.0
