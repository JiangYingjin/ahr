"""Event store protocols — typed contracts for event persistence."""
from __future__ import annotations

from typing import Any, Callable, Protocol


class EventSink(Protocol):
    """事件写端：Agent 通过它持久化运行时事件。"""
    def record(self, event: Any, thread_id: str = "main") -> None: ...
    def flush(self) -> None: ...


class NullEventSink:
    """空实现：TUI 等无需持久化的场景。"""
    def record(self, event: Any, thread_id: str = "main") -> None:
        pass
    def flush(self) -> None:
        pass


class WorkerEventSink:
    """桥接：将 EventSink.record(Event, thread_id) 转发为 (worker_id, dict)。

    子 Agent 的事件通过此 sink 写入父 JSONL 的独立 thread_id 下。
    """
    def __init__(self, sink: Callable[[str, dict[str, Any]], Any], worker_id: str) -> None:
        self._sink: Callable[[str, dict[str, Any]], Any] = sink
        self._worker_id: str = worker_id

    def record(self, event: Any, thread_id: str = "main") -> None:
        d: dict[str, Any] = event.to_dict() if hasattr(event, "to_dict") else {}
        d["thread_id"] = self._worker_id
        self._sink(self._worker_id, d)

    def flush(self) -> None:
        pass
