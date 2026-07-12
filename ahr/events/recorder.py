"""事件记录器，带自动序号和状态重建。

EventRecorder：写入具有自动递增 (thread_id, seq) 的事件
reconstruct_state：从事件中为任意线程重建 (messages, state)
"""

import json
import os
import threading
from collections import defaultdict
from pathlib import Path
from typing import Optional

from ahr.events.schema import Event, SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from harness.core.types import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage


class EventRecorder:
    """写入具有每个线程自动递增序号的事件。"""

    def __init__(self, path: str, flush_interval: int = 50):
        self.path = path
        self._flush_interval = flush_interval
        self._seq: dict[str, int] = defaultdict(int)
        self._count = 0
        self._buf: list[str] = []
        self._lock = threading.Lock()

    def record(self, event: Event, thread_id: str = "main"):
        """记录一个类型化事件，自动添加线程 ID 和序号。"""
        with self._lock:
            self._seq[thread_id] += 1
            event.seq = self._seq[thread_id]
            event.thread_id = thread_id
            self._buf.append(event.to_jsonl())
            self._count += 1
            if self._count % self._flush_interval == 0:
                self.flush()

    def record_raw(self, event_type: str, data: dict, thread_id: str = "main"):
        """从原始字典记录事件（无类型化 Event）。
        由子 agent 的 event_sink 使用，避免跨包导入。线程安全。"""
        with self._lock:
            self._seq[thread_id] += 1
            from datetime import datetime
            record = {
                "type": event_type, "thread_id": thread_id,
                "seq": self._seq[thread_id], "ts": datetime.now().astimezone().isoformat(),
                **{k: v for k, v in data.items() if k != "type"},
            }
            self._buf.append(json.dumps(record, ensure_ascii=False, default=str))
            self._count += 1
            if self._count % self._flush_interval == 0:
                self.flush()

    def flush(self):
        """将缓冲区事件写入磁盘并同步。"""
        if self._buf and self._f:
            self._f.write("\n".join(self._buf) + "\n")
            self._f.flush()
            os.fsync(self._f.fileno())
            self._buf.clear()

    @property
    def count(self) -> int:
        """已记录的事件总数。"""
        return self._count

    def __enter__(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        self._seq = self._scan_existing()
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

    def __exit__(self, *args):
        self.flush()
        if self._f:
            self._f.close()


def load_events(path: str) -> list[dict]:
    """从 JSONL 文件读取所有事件。"""
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def thread_events(events: list[dict], thread_id: str = "main") -> list[dict]:
    """筛选特定线程的事件，按序号排序。"""
    es = [e for e in events if e.get("thread_id", "main") == thread_id]
    es.sort(key=lambda e: e.get("seq", 0))
    return es


def reconstruct_state(events: list[dict], thread_id: str = "main",
                      up_to_seq: Optional[int] = None) -> tuple[list[BaseMessage], dict, list[dict]]:
    """从事件为给定线程重建 (messages, state)。

    返回：
        (messages 列表, state 字典, pending_tool_calls 列表)
        pending_tool_calls 是中断未完成（中途停止）的 tool_calls，
        恢复执行前应重新执行。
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
                pass  # 字段相同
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

    # 收集待处理（孤立）的 tool_calls，恢复时需要重新执行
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

    # 去除孤立的 tool_calls — 在恢复重新执行之后运行
    # （resume.py 先追加 ToolMessages，然后这个剥离操作无害地运行，
    #   因为重新执行的工具现在有匹配的 ToolMessages）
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
        # 如果有待重新执行的 tool_calls，则不剥离
        # （它们会添加匹配的 ToolMessages）
        orphaned = [tc for tc in m.tool_calls if tc.get("id") not in tool_ids_after]
        if orphaned and any(tc.get("id") in {p.get("id") for p in pending_tool_calls} for tc in orphaned):
            continue  # 保留 — 恢复将重新执行并添加 ToolMessages
        m.tool_calls = [tc for tc in m.tool_calls if tc.get("id") in tool_ids_after]
        if not m.tool_calls:
            m.tool_calls = None

    return messages, state, pending_tool_calls
