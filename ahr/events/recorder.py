"""Event recorder with auto-seq and state reconstruction.

EventRecorder:  writes events with auto-incrementing (thread_id, seq)
reconstruct_state:  rebuilds (messages, state) from events for any thread
"""

import json
import os
import threading
from collections import defaultdict
from pathlib import Path
from typing import Optional

from ahr.events.schema import Event, SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone, _run_id
from harness.core.types import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage


class EventRecorder:
    """Writes events with auto-incrementing seq per thread_id."""

    def __init__(self, path: str, flush_interval: int = 50):
        self.path = path
        self._flush_interval = flush_interval
        self._seq: dict[str, int] = defaultdict(int)
        self._count = 0
        self._buf: list[str] = []
        self._run_id = _run_id()
        self._lock = threading.Lock()

    def record(self, event: Event, thread_id: str = "main"):
        with self._lock:
            self._seq[thread_id] += 1
            event.seq = self._seq[thread_id]
            event.thread_id = thread_id
            event.run_id = self._run_id
            self._buf.append(event.to_jsonl())
            self._count += 1
            if self._count % self._flush_interval == 0:
                self.flush()

    def record_raw(self, event_type: str, data: dict, thread_id: str = "main"):
        """Record an event from a raw dict (no typed Event).
        Used by subagent event_sink to avoid cross-package imports. Thread-safe."""
        with self._lock:
            self._seq[thread_id] += 1
            from datetime import datetime
            record = {
                "type": event_type, "thread_id": thread_id,
                "seq": self._seq[thread_id], "ts": datetime.now().astimezone().isoformat(),
                "run_id": self._run_id, "event_version": 1,
                **{k: v for k, v in data.items() if k != "type"},
            }
            self._buf.append(json.dumps(record, ensure_ascii=False, default=str))
            self._count += 1
            if self._count % self._flush_interval == 0:
                self.flush()

    def flush(self):
        if self._buf and self._f:
            self._f.write("\n".join(self._buf) + "\n")
            self._f.flush()
            os.fsync(self._f.fileno())
            self._buf.clear()

    @property
    def count(self) -> int:
        return self._count

    def __enter__(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        # Scan existing file to initialize seq + inherit existing run_id
        seq, existing_run_id = self._scan_existing()
        self._seq = seq
        if existing_run_id:
            self._run_id = existing_run_id
        return self

    def _scan_existing(self) -> tuple[dict[str, int], str]:
        """Read existing file to find max seq per thread + existing run_id."""
        seq: dict[str, int] = defaultdict(int)
        run_id: str = ""
        if not os.path.exists(self.path):
            return seq, run_id
        try:
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    e = json.loads(line)
                    tid = e.get("thread_id", "main")
                    s = e.get("seq", 0)
                    if s > seq.get(tid, 0):
                        seq[tid] = s
                    if not run_id:
                        run_id = e.get("run_id", "")
        except (json.JSONDecodeError, OSError):
            pass
        return seq, run_id

    def __exit__(self, *args):
        self.flush()
        if self._f:
            self._f.close()


def load_events(path: str) -> list[dict]:
    """Read all events from a JSONL file."""
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def thread_events(events: list[dict], thread_id: str = "main") -> list[dict]:
    """Filter events for a specific thread, sorted by seq."""
    es = [e for e in events if e.get("thread_id", "main") == thread_id]
    es.sort(key=lambda e: e.get("seq", 0))
    return es


def reconstruct_state(events: list[dict], thread_id: str = "main",
                      up_to_seq: Optional[int] = None) -> tuple[list[BaseMessage], dict, list[dict]]:
    """Rebuild (messages, state) from events for a given thread.

    Returns:
        (messages list, state dict, pending_tool_calls list)
        pending_tool_calls are tool_calls that were orphaned (stopped mid-execution)
        and should be re-executed before resuming.
    """
    messages: list[BaseMessage] = []
    state = {"step_count": 0, "total_tokens": 0, "tool_calls": 0,
             "errors": [], "tool_results": []}

    for e in thread_events(events, thread_id):
        if up_to_seq is not None and e["seq"] >= up_to_seq:
            break

        t = e["type"]
        ev = e.get("event_version", 1)

        if t == "session_init":
            messages = [SystemMessage(content=e.get("system_prompt", ""))]
            state["model"] = e.get("model", "")
            state["tools"] = e.get("tools", [])

        elif t == "user_message":
            messages.append(HumanMessage(content=e.get("content", "")))

        elif t == "llm_response":
            content = e.get("content", "")
            tc = e.get("tool_calls", [])
            usage = e.get("usage", {})
            if ev == 1:
                pass  # same fields
            msg = AIMessage(content=content, tool_calls=tc or None)
            if usage:
                msg.usage_metadata = {
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                }
            messages.append(msg)
            state["step_count"] += 1
            state["total_tokens"] += (
                usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            )
            state["tool_calls"] += len(tc)

        elif t == "tool_result":
            messages.append(ToolMessage(
                content=e.get("content", ""),
                tool_call_id=e.get("tool_call_id", ""),
                name=e.get("tool", ""),
            ))
            if not e.get("success", True):
                state["errors"].append(f"{e.get('tool', '?')}: failed")

        elif t == "agent_done":
            state["done"] = True
            if e.get("errors"):
                state["errors"].extend(e["errors"])

    # Collect pending (orphaned) tool_calls that need re-execution on resume
    pending_tool_calls: list[dict] = []
    for i, m in enumerate(messages):
        if not isinstance(m, AIMessage) or not m.tool_calls:
            continue
        tool_ids_after = set()
        for j in range(i + 1, len(messages)):
            n = messages[j]
            if isinstance(n, (HumanMessage, AIMessage)):
                break
            if isinstance(n, ToolMessage) and hasattr(n, "tool_call_id"):
                tool_ids_after.add(n.tool_call_id)
        for tc in m.tool_calls:
            if tc.get("id") not in tool_ids_after:
                pending_tool_calls.append(tc)

    # Strip orphaned tool_calls — run AFTER resume re-executes pending ones
    # (resume.py appends ToolMessages first, then this stripping runs harmlessly
    #  because the re-executed tools now have matching ToolMessages)
    for i, m in enumerate(messages):
        if not isinstance(m, AIMessage) or not m.tool_calls:
            continue
        tool_ids_after = set()
        for j in range(i + 1, len(messages)):
            n = messages[j]
            if isinstance(n, (HumanMessage, AIMessage)):
                break
            if isinstance(n, ToolMessage) and hasattr(n, "tool_call_id"):
                tool_ids_after.add(n.tool_call_id)
        # Don't strip if there are pending tool_calls to re-execute
        # (they will add matching ToolMessages)
        orphaned = [tc for tc in m.tool_calls if tc.get("id") not in tool_ids_after]
        if orphaned and any(tc.get("id") in {p.get("id") for p in pending_tool_calls} for tc in orphaned):
            continue  # keep them — resume will re-execute and add ToolMessages
        m.tool_calls = [tc for tc in m.tool_calls if tc.get("id") in tool_ids_after]
        if not m.tool_calls:
            m.tool_calls = None

    return messages, state, pending_tool_calls
