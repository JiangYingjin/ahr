"""Event store protocols — typed contracts for event persistence."""
from __future__ import annotations

from typing import Any, Protocol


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
