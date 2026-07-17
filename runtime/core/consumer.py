"""事件消费者：编排 Printer + EventSink + meta 聚合。

关注点分离：
  - Printer: 纯 UI 输出（可注入 NullPrinter 或 ConsolePrinter）
  - EventSink: 事件持久化
  - EventConsumer: 协调两者 + 聚合运行 meta

Engine.recorded_invoke() 为向后兼容的薄壳。"""
from __future__ import annotations

import time
from typing import Any, AsyncGenerator, Callable, Protocol

from runtime.core.types import (
    StreamEvent, StopToken,
    CONTENT, REASONING, TOOL_START, TOOL_RESULT, LLM_RESPONSE, TURN_DONE,
)
from runtime.events.protocol import EventSink, NullEventSink


class Printer(Protocol):
    """UI 输出协议。Engine 不再直接处理控制台输出。"""

    def on_content(self, text: str, accumulated: str) -> None: ...

    def on_reasoning(self, text: str) -> None: ...

    def on_tool_start(self, name: str, args: dict, tool_count: int, args_str: str) -> None: ...

    def on_tool_result(self, name: str, content: str, duration: float,
                       success: bool, seq: int, args_str: str) -> None: ...


class NullPrinter:
    """静默实现：测试/子 Agent 使用。"""

    def on_content(self, text: str, accumulated: str) -> None:
        pass

    def on_reasoning(self, text: str) -> None:
        pass

    def on_tool_start(self, name: str, args: dict, tool_count: int, args_str: str) -> None:
        pass

    def on_tool_result(self, name: str, content: str, duration: float,
                       success: bool, seq: int, args_str: str) -> None:
        pass


class ConsolePrinter:
    """彩色终端输出：CLI 使用。"""

    _in_reasoning: bool = False

    def on_content(self, text: str, accumulated: str) -> None:
        if self._in_reasoning:
            print("\n", flush=True)
            self._in_reasoning = False
        print(text, end="", flush=True)

    def on_reasoning(self, text: str) -> None:
        if not self._in_reasoning:
            print("\n🧠 ", end="", flush=True)
            self._in_reasoning = True
        print(text, end="", flush=True)

    def on_tool_start(self, name: str, args: dict, tool_count: int, args_str: str) -> None:
        if self._in_reasoning:
            print("", flush=True)
            self._in_reasoning = False
        print(f"\n🔧 [{tool_count}] {name}({args_str})", flush=True)

    def on_tool_result(self, name: str, content: str, duration: float,
                       success: bool, seq: int, args_str: str) -> None:
        print(f"\n{'✅' if success else '❌'} [{seq}] {name}({args_str}) {f'({duration:.0f}ms)' if duration else ''}", flush=True)
        for line in str(content)[:200].splitlines():
            print(f"  {line}", flush=True)


class EventConsumer:
    """订阅 astream_events 事件流，委托 Printer + EventSink。

    Usage::

        consumer = EventConsumer(printer=ConsolePrinter(), sink=event_recorder)
        llm_calls, meta = await consumer.consume(
            engine.astream_events(task, thread_id="main"),
        )
    """

    def __init__(self, printer: Printer | None = None, sink: EventSink | None = None,
                 meta_writer: Callable[[dict], None] | None = None) -> None:
        self.printer: Printer = printer or NullPrinter()
        self.sink: EventSink = sink or NullEventSink()
        self._meta_writer = meta_writer

    async def consume(
        self,
        stream: AsyncGenerator[StreamEvent, None],
        thread_id: str = "default",
        stop_token: StopToken | None = None,
    ) -> tuple[int, dict]:
        """消费事件流，返回 (llm_calls, meta)。"""
        from runtime.events.schema import LLMResponse, ToolResult, TurnDone

        llm_calls: int = 0
        tool_count: int = 0
        tool_ids: dict[str, int] = {}
        tool_args: dict[str, str] = {}
        meta: dict = {
            "tool_calls": 0, "_llm_calls": 0, "last_output": "",
            "prompt_tokens": 0, "completion_tokens": 0,
            "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "cost": 0,
            "tool_log": [],
        }
        _first_event_time: float = time.monotonic()

        async for ev in stream:
            if stop_token and stop_token.is_set:
                break

            if ev.type == CONTENT:
                self.printer.on_content(ev.data[0], ev.data[1])

            elif ev.type == REASONING:
                self.printer.on_reasoning(ev.data)

            elif ev.type == TOOL_START:
                name: str = ev.data[0]
                targs: dict | None = ev.data[1]
                call_id: str = ev.data[2] if len(ev.data) >= 3 else ""
                tool_count += 1
                if call_id:
                    tool_ids[call_id] = tool_count
                    tool_args[call_id] = ", ".join(f"{k}={v!r}" for k, v in (targs or {}).items())
                meta["tool_log"].append({"name": name, "args": targs or {}, "seq": tool_count})
                self.printer.on_tool_start(name, targs or {}, tool_count, tool_args.get(call_id, ""))

            elif ev.type == TOOL_RESULT:
                tool_name: str = ev.data[0]
                content: str = ev.data[1]
                call_id: str = ev.data[2] if len(ev.data) >= 3 else ""
                dur: float = ev.data[3] if len(ev.data) >= 4 else 0.0
                n: int = tool_ids.pop(call_id, tool_count) if call_id else tool_count
                args_str: str = tool_args.pop(call_id, "") if call_id else ""
                success: bool = not str(content).startswith("Error")
                for entry in meta["tool_log"]:
                    if entry["name"] == tool_name and entry.get("seq") == n:
                        entry["result_preview"] = str(content)[:200]
                        entry["success"] = success
                        break
                self.printer.on_tool_result(tool_name, content, dur, success, n, args_str)
                self.sink.record(ToolResult(
                    content=str(content), tool=tool_name,
                    tool_call_id=call_id, success=success, duration_ms=dur,
                ))
                meta["tool_calls"] += 1

            elif ev.type == LLM_RESPONSE:
                d: dict = ev.data
                llm_calls += 1
                u: dict = d.get("usage", {}) or {}
                meta["prompt_tokens"] += u.get("prompt_tokens", 0)
                meta["completion_tokens"] += u.get("completion_tokens", 0)
                meta["input_tokens"] += u.get("input_tokens", 0)
                meta["cache_read_tokens"] += u.get("cache_read_tokens", 0)
                cd: dict = u.get("cost_details") or {}
                meta["cost"] += cd.get("upstream_inference_cost", 0) or 0
                self.sink.record(LLMResponse(
                    content=d.get("content", ""), tool_calls=d.get("tool_calls", []),
                    usage=d.get("usage", {}), model=d.get("model", ""),
                    generation_id=d.get("generation_id", ""),
                    reasoning=d.get("reasoning", ""),
                    duration_ms=d.get("duration_ms", 0.0),
                    ttft_ms=d.get("ttft_ms", 0.0),
                    tps=d.get("tps", 0.0),
                    cache_rate=d.get("cache_rate", 0.0),
                    cost=d.get("cost", 0.0),
                ))
                if d.get("tool_calls"):
                    self.sink.flush()
                if self._meta_writer:
                    self._meta_writer({
                        "steps": llm_calls,
                        "tool_calls": meta["tool_calls"],
                        "prompt_tokens": meta["prompt_tokens"],
                        "completion_tokens": meta["completion_tokens"],
                        "cache_read_tokens": meta["cache_read_tokens"],
                        "input_tokens": meta["input_tokens"],
                        "cost": meta["cost"],
                    })

            elif ev.type == TURN_DONE:
                meta["last_output"], _state = ev.data
                meta["_llm_calls"] = llm_calls
                errors = _state.errors if hasattr(_state, "errors") else _state.get("errors", [])
                if errors:
                    meta["errors"] = meta.get("errors", []) + errors
                self.sink.record(TurnDone(
                    thread_id=thread_id, steps=llm_calls,
                    tool_calls=meta["tool_calls"],
                    total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
                    prompt_tokens=meta["prompt_tokens"],
                    completion_tokens=meta["completion_tokens"],
                    input_tokens=meta["input_tokens"],
                    cache_read_tokens=meta["cache_read_tokens"],
                    cache_rate=round(meta["cache_read_tokens"] / max(meta["prompt_tokens"], 1), 4),
                    cost=meta["cost"],
                    total_duration_ms=round((time.monotonic() - _first_event_time) * 1000, 1),
                    errors=errors,
                ))

        meta["total_duration_ms"] = round((time.monotonic() - _first_event_time) * 1000, 1)
        return llm_calls, meta
