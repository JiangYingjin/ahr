"""事件记录器，带自动序号和状态重建。

EventRecorder：写入具有自动递增 (thread_id, seq) 的事件
reconstruct_state：从事件中为任意线程重建 (messages, state)
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from typing import IO, Any
from dataclasses import dataclass
from pathlib import Path

from runtime.events.schema import Event
from runtime.core.types import BaseMessage, UserMessage, AssistantMessage, ToolMessage, SystemMessage, ToolCall


@dataclass
class ReconstructedSession:
    messages: list[BaseMessage]
    state: dict[str, Any]
    pending_tool_calls: list[dict[str, Any]]
    thread_seqs: dict[str, int]


class EventRecorder:
    """写入具有每个线程自动递增序号的事件。"""

    def __init__(self, path: str, flush_interval: int = 50) -> None:
        self.path: str = path
        self._flush_interval: int = flush_interval
        self._seq: dict[str, int] = defaultdict(int)
        self._count: int = 0
        self._buf: list[str] = []
        self._lock = threading.Lock()
        self._f: IO[str] | None = None
        self._live_meta: dict[str, Any] = {
            "steps": 0, "turns": 0, "tool_calls": 0,
            "prompt_tokens": 0, "completion_tokens": 0,
            "cache_read_tokens": 0, "input_tokens": 0, "cost": 0,
        }

    def record(self, event: Event, thread_id: str = "main") -> None:
        """记录一个类型化事件，自动添加线程 ID 和序号。"""
        with self._lock:
            self._seq[thread_id] += 1
            event.seq = self._seq[thread_id]
            event.thread_id = thread_id
            self._update_meta(event.to_dict())
            self._buf.append(event.to_jsonl())
            self._count += 1
            if self._count % self._flush_interval == 0:
                self.flush()

    def record_raw(self, event_type: str, data: dict[str, Any], thread_id: str = "main") -> None:
        """从原始字典记录事件（无类型化 Event）。
        由子 agent 的 event_sink 使用，避免跨包导入。线程安全。"""
        with self._lock:
            self._seq[thread_id] += 1
            from datetime import datetime
            record = {
                "type": event_type, "thread_id": thread_id,
                "seq": self._seq[thread_id], "ts": datetime.now().astimezone().isoformat(),
                **{k: v for k, v in data.items() if k not in ("type", "seq")},
            }
            self._update_meta(record)
            self._buf.append(json.dumps(record, ensure_ascii=False, default=str))
            self._count += 1
            if self._count % self._flush_interval == 0:
                self.flush()

    def _update_meta(self, data: dict[str, Any]) -> None:
        """从事件字典增量更新运行 meta 计数。"""
        t = data.get("type", "")
        if t == "llm_response":
            self._live_meta["steps"] += 1
            usage = data.get("usage", {}) or {}
            self._live_meta["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
            self._live_meta["completion_tokens"] += usage.get("completion_tokens", 0) or 0
            self._live_meta["input_tokens"] += usage.get("input_tokens", 0) or 0
            self._live_meta["cache_read_tokens"] += usage.get("cache_read_tokens", 0) or 0
            cd = usage.get("cost_details", {}) or {}
            self._live_meta["cost"] += cd.get("upstream_inference_cost", 0) or 0
        elif t == "tool_result":
            self._live_meta["tool_calls"] += 1
        elif t == "turn_done":
            self._live_meta["turns"] += 1

    def _flush_meta(self) -> None:
        """将运行 meta 写入磁盘。"""
        meta_path = Path(self.path).parent / "meta.json"
        current = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        current["status"] = "running"
        current.update(self._live_meta)
        meta_path.write_text(json.dumps(current, ensure_ascii=False))

    def flush(self) -> None:
        """将缓冲区事件写入磁盘并同步。"""
        if self._buf and self._f:
            self._f.write("\n".join(self._buf) + "\n")
            self._f.flush()
            os.fsync(self._f.fileno())
            self._buf.clear()
        self._flush_meta()

    @property
    def count(self) -> int:
        """已记录的事件总数。"""
        return self._count

    def __enter__(self) -> EventRecorder:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        self._seq = self._scan_existing()
        self._flush_meta()
        return self

    def _scan_existing(self) -> dict[str, int]:
        """读取已有文件，找出每个线程的最大序号。"""
        seq: dict[str, int] = defaultdict(int)
        if not os.path.exists(self.path):
            return seq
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
        except (json.JSONDecodeError, OSError):
            pass
        return seq

    def __exit__(self, *args: Any) -> None:
        self.flush()
        if self._f:
            self._f.close()


def load_events(path: str) -> list[dict[str, Any]]:
    """从 JSONL 文件读取所有事件。"""
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def thread_events(events: list[dict[str, Any]], thread_id: str = "main") -> list[dict[str, Any]]:
    """筛选特定线程的事件，按序号排序。"""
    es = [e for e in events if e.get("thread_id", "main") == thread_id]
    es.sort(key=lambda e: e.get("seq", 0))
    return es


def detect_pending_tool_calls(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """扫描 llm_response 事件中缺少匹配 tool_result 的 tool_calls。"""
    tool_result_ids = {
        e.get("tool_call_id")
        for e in events
        if e.get("type") == "tool_result" and e.get("tool_call_id")
    }
    pending = []
    for e in events:
        if e.get("type") != "llm_response":
            continue
        for tc in e.get("tool_calls", []):
            if tc.get("id") not in tool_result_ids:
                tc.setdefault("thread_id", e.get("thread_id", "main"))
                pending.append(tc)
    return pending


def strip_orphan_tool_results(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """移除没有对应 tool_call 的 tool_result 事件。"""
    tool_call_ids = {
        tc.get("id")
        for e in events
        if e.get("type") == "llm_response"
        for tc in e.get("tool_calls", [])
    }
    return [
        e for e in events
        if e.get("type") != "tool_result" or e.get("tool_call_id") in tool_call_ids
    ]


def _accumulate_messages(events: list[dict[str, Any]], thread_id: str = "main",
                         up_to_seq: int | None = None) -> list[BaseMessage]:
    """从事件重建消息列表（不含 tool_call 剥离逻辑）。"""
    messages: list[BaseMessage] = []
    for e in thread_events(events, thread_id):
        if up_to_seq is not None and e["seq"] >= up_to_seq:
            break
        t = e["type"]
        if t == "session_init":
            messages = [SystemMessage(content=e.get("system_prompt", ""))]
        elif t == "user_message":
            messages.append(UserMessage(content=e.get("content", "")))
        elif t == "llm_response":
            content = e.get("content", "")
            raw_tc = e.get("tool_calls", []) or []
            tc = [ToolCall(name=t["name"], args=t.get("args", {}), id=t.get("id", ""))
                  for t in raw_tc]
            usage = e.get("usage", {})
            msg = AssistantMessage(content=content, tool_calls=tc or None)
            if usage:
                msg.usage_metadata = {
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                }
            messages.append(msg)
        elif t == "tool_result":
            messages.append(ToolMessage(
                content=e.get("content", ""),
                tool_call_id=e.get("tool_call_id", ""),
                name=e.get("tool", ""),
            ))
    return messages


def _accumulate_state(events: list[dict[str, Any]], thread_id: str = "main",
                      up_to_seq: int | None = None) -> dict[str, Any]:
    """从事件累积 llm 调用状态。"""
    state = {"llm_calls": 0, "total_tokens": 0, "tool_calls": 0,
             "errors": [], "tool_results": []}
    for e in thread_events(events, thread_id):
        if up_to_seq is not None and e["seq"] >= up_to_seq:
            break
        t = e["type"]
        if t == "session_init":
            state["model"] = e.get("model", "")
            state["tools"] = e.get("tools", [])
        elif t == "llm_response":
            usage = e.get("usage", {})
            state["llm_calls"] += 1
            state["total_tokens"] += (
                usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            )
            state["tool_calls"] += len(e.get("tool_calls", []))
        elif t == "tool_result":
            if not e.get("success", True):
                state["errors"].append(f"{e.get('tool', '?')}: failed")
        elif t == "turn_done":
            state["done"] = True
            if e.get("errors"):
                state["errors"].extend(e["errors"])
    return state


def _calc_thread_seqs(events: list[dict[str, Any]]) -> dict[str, int]:
    """计算每个线程的最大 seq。"""
    seqs: dict[str, int] = {}
    for e in events:
        tid = e.get("thread_id", "main")
        s = e.get("seq", 0)
        if s > seqs.get(tid, 0):
            seqs[tid] = s
    return seqs


def reconstruct_state(events: list[dict[str, Any]], thread_id: str = "main",
                      up_to_seq: int | None = None) -> ReconstructedSession:
    """从事件为给定线程重建 ReconstructedSession。

    先剥离孤立的 tool_result 事件，再重建消息、状态和待处理 tool_calls。
    """
    events = strip_orphan_tool_results(events)
    return ReconstructedSession(
        messages=_accumulate_messages(events, thread_id, up_to_seq),
        state=_accumulate_state(events, thread_id, up_to_seq),
        pending_tool_calls=detect_pending_tool_calls(events),
        thread_seqs=_calc_thread_seqs(events),
    )
