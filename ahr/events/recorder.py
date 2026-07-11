"""JSONL event recorder and replay engine."""

import json
import os
from pathlib import Path
from typing import Optional

from ahr.events.schema import TraceEvent, LLMResponse, ToolCall, ToolResult


class EventRecorder:
    """Writes events to a JSONL file with buffered I/O."""

    def __init__(self, path: str, flush_interval: int = 100):
        self.path = path
        self._flush_interval = flush_interval
        self._count = 0
        self._buf: list[str] = []

    def __enter__(self):
        os.makedirs(Path(self.path).parent, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8")
        return self

    def __exit__(self, *args):
        self.flush()
        self._f.close()

    def record(self, event: TraceEvent):
        line = event.to_jsonl()
        self._buf.append(line)
        self._count += 1
        if self._count % self._flush_interval == 0:
            self.flush()

    def record_raw(self, event_type: str, data: dict):
        data["type"] = event_type
        import json as _json
        line = _json.dumps(data, ensure_ascii=False, default=str)
        self._buf.append(line)
        self._count += 1
        if self._count % self._flush_interval == 0:
            self.flush()

    def flush(self):
        if self._buf:
            self._f.write("\n".join(self._buf) + "\n")
            self._f.flush()
            self._buf.clear()

    @property
    def count(self) -> int:
        return self._count


class EventReplay:
    """Reads JSONL events for replay and analysis."""

    def __init__(self, path: str):
        self.path = path
        self.events: list[dict] = []
        self._load()

    def _load(self):
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.events.append(json.loads(line))

    def filter(self, event_type: str) -> list[dict]:
        return [e for e in self.events if e.get("type") == event_type]

    @property
    def tool_calls(self) -> list[dict]:
        return self.filter("tool_call")

    @property
    def llm_requests(self) -> list[dict]:
        return self.filter("llm_response")

    @property
    def errors(self) -> list[dict]:
        return self.filter("agent_error")

    def total_cost(self) -> float:
        return sum(e.get("cost", 0) for e in self.filter("llm_response"))

    def total_tokens(self) -> int:
        return sum(e.get("input_tokens", 0) + e.get("output_tokens", 0)
                   for e in self.filter("llm_response"))

    def summary(self) -> dict:
        return {
            "total_events": len(self.events),
            "tool_calls": len(self.tool_calls),
            "llm_requests": len(self.llm_requests),
            "errors": len(self.errors),
            "total_tokens": self.total_tokens(),
            "total_cost": round(self.total_cost(), 6),
            "duration_ms": self._total_duration(),
        }

    def _total_duration(self) -> float:
        starts = self.filter("agent_start")
        completes = self.filter("agent_complete")
        if starts and completes:
            return completes[-1].get("duration_ms", 0)
        return 0


class ReplayRunner:
    """Runs agent with mock LLM responses from a recorded JSONL."""

    def __init__(self, replay_path: str):
        self.replay = EventReplay(replay_path)
        self._llm_idx = 0

    def next_llm_response(self) -> Optional[dict]:
        llms = self.replay.filter("llm_request")
        if self._llm_idx < len(llms):
            resp = llms[self._llm_idx]
            self._llm_idx += 1
            return resp
        return None
