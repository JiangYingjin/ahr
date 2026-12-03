"""运行生命周期：一次运行的事件记录与结果聚合。

所有 session 函数是纯 async，库消费者直接 ``await``。
CLI 在命令行层用 ``asyncio.run()`` 桥接。
"""
from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path
from typing import Any, Callable

from runtime.core.agent import Engine
from runtime.events.schema import SessionInit, UserMessage
from runtime.events.recorder import EventRecorder, load_events, reconstruct_state
from runtime.events.store import (
    RunResult, aggregate_usage, run_dir as _resolve_run_dir,
    new_run_dir, read_meta, write_meta, write_status,
)


class _Tee:
    def __init__(self, path: Path, append: bool = False):
        self._orig = sys.stdout
        self._f = open(path, "a" if append else "w", encoding="utf-8")

    def write(self, text: str):
        self._orig.write(text); self._orig.flush()
        self._f.write(text); self._f.flush()

    def flush(self):
        self._orig.flush(); self._f.flush()

    def close(self):
        self._f.close()


def _inject_sink(
    runtime: Engine,
    sink_fn: Callable[[str, dict[str, Any]], Any] | None,
) -> None:
    """为 runtime 的 task 工具设置事件 sink。"""
    runtime.set_task_sink(sink_fn)


async def run_session(
    runtime: Engine,
    task: str,
    run_id: str | None = None,
    verbose: bool = True,
    log_file: bool = True,
    max_steps: int | None = None,
) -> RunResult:
    # 显式参数优先；否则用已采用 harness 改动的预算；最后回落默认 25。
    max_steps = max_steps or getattr(runtime, "max_steps_hint", None) or 25
    run_dir: Path = new_run_dir(run_id)
    events_path: Path = run_dir / "events.jsonl"

    if verbose:
        print(f"run:   {run_dir.name}")
        print(f"pid:   {os.getpid()}")
        print(f"jsonl: {events_path}")
        print(f"log:   {run_dir / 'run.log'}")
        print()

    model_name: str = runtime.llm.model_name
    write_meta(run_dir, {"run_id": run_dir.name, "model": model_name,
                          "steps": 0, "turns": 0, "prompt_tokens": 0, "completion_tokens": 0,
                          "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})

    with EventRecorder(str(events_path), flush_interval=5) as rec:
        sink_fn = lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main"))
        _inject_sink(runtime, sink_fn)
        rec.record(SessionInit(system_prompt=runtime.system_prompt,
                                tools=[t.name for t in runtime.tools], model=model_name))
        rec.record(UserMessage(content=task))
        _, meta = await runtime.recorded_invoke(task, rec, run_id=run_dir.name, max_steps=max_steps)

    meta.update(aggregate_usage(events_path))
    write_status(run_dir, "done", meta)
    _maybe_extract_memory(events_path, run_dir.name)
    return RunResult(run_dir=run_dir, steps=meta["steps"],
                     tool_calls=meta["tool_calls"], status="done", meta=meta)


def _maybe_extract_memory(events_path: Path, run_id: str) -> None:
    """按配置在 run 结束时提取显式偏好（默认关闭，失败不影响主流程）。"""
    from runtime.settings import settings
    if getattr(settings, "memory_extract", "off") != "on":
        return
    try:
        from runtime.memory.extract import extract_from_run
        extract_from_run(str(events_path), domain=settings.memory_domain)
    except Exception as exc:  # 提取失败不能影响 run 结果
        print(f"⚠ memory extract failed: {exc}")


async def resume_session(
    runtime: Engine,
    run_id: str,
    task: str = "",
    mock_llm: object = None,
    verbose: bool = True,
    log_file: bool = True,
    max_steps: int = 25,
) -> RunResult:
    run_dir: Path = _resolve_run_dir(run_id)
    events_path: Path = run_dir / "events.jsonl"
    if not run_dir.exists():
        raise FileNotFoundError(f"run '{run_id}' not found at {run_dir}")
    if log_file:
        tee = _Tee(run_dir / "run.log", append=True)
        old_stdout: Any = sys.stdout
        sys.stdout = tee
    try:
        all_events = load_events(str(events_path))
        session = reconstruct_state(all_events)
        messages, state = session.messages, session.state
        pending_tc = session.pending_tool_calls

        if pending_tc:
            summary = "; ".join(
                f"{tc['name']}({', '.join(f'{k}={v!r}' for k, v in tc.get('args', {}).items())})"
                for tc in pending_tc)
            if verbose:
                print(f"⚠ {len(pending_tc)} pending tool call(s) discarded: {summary}")
            for msg in reversed(messages):
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    pending_ids = {ptc["id"] for ptc in pending_tc}
                    msg.tool_calls = [tc for tc in msg.tool_calls
                                      if tc.id not in pending_ids]
                    break

        if verbose:
            print(f"resume {run_dir.name}  +{task!r}" if task else f"resume {run_dir.name}  (continue)")

        rt = runtime
        if mock_llm:
            from runtime.factory import build_runtime
            rt = build_runtime(llm_override=mock_llm)
        rt._sessions.set_raw("main", messages, state)

        with EventRecorder(str(events_path), flush_interval=5) as rec:
            sink_fn = lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main"))
            _inject_sink(runtime, sink_fn)
            if task:
                rec.record(UserMessage(content=task))
            _, meta = await rt.recorded_invoke(task or "continue", rec, run_id=run_dir.name, thread_id="main", max_steps=max_steps)

        rec.flush()
        usage = aggregate_usage(events_path)
        write_status(run_dir, "done", {"steps": usage["steps"], "turns": usage["turns"], "tool_calls": usage["tool_calls"],
                       "prompt_tokens": usage["prompt_tokens"],
                       "completion_tokens": usage["completion_tokens"],
                       "cache_rate": usage["cache_rate"], "cost": usage["cost"]})
        if verbose:
            print(f"+{usage['steps']} steps, {usage['tool_calls']} tool calls")
        return RunResult(run_dir=run_dir, steps=usage["steps"], tool_calls=usage["tool_calls"], status="done", meta=meta)
    finally:
        if log_file:
            sys.stdout = old_stdout


async def fork_session(
    runtime: Engine,
    source_id: str,
    at: str,
    task: str,
    verbose: bool = True,
    log_file: bool = True,
    max_steps: int = 25,
) -> RunResult:
    source_dir: Path = _resolve_run_dir(source_id)
    events_path: Path = source_dir / "events.jsonl"
    all_events = load_events(str(events_path))
    thread_id, seq_str = at.split(":")
    fork_seq = int(seq_str)
    session = reconstruct_state(all_events, thread_id=thread_id, up_to_seq=fork_seq)
    messages, state = session.messages, session.state

    new_dir = new_run_dir()
    new_events = new_dir / "events.jsonl"
    write_meta(new_dir, {"run_id": new_dir.name, "model": state.get("model", ""),
                          "parent": source_id, "fork_at": {thread_id: fork_seq}})
    copied = 0
    with open(new_events, "w") as f:
        for e in all_events:
            if e.get("thread_id") != thread_id:
                continue
            if e.get("seq", 0) >= fork_seq:
                break
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            copied += 1

    if log_file:
        tee = _Tee(new_dir / "run.log")
        old_stdout: Any = sys.stdout
        sys.stdout = tee
    try:
        runtime._sessions.set_raw("fork", messages, state)

        with EventRecorder(str(new_events), flush_interval=5) as rec:
            sink_fn = lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main"))
            _inject_sink(runtime, sink_fn)
            rec.record(UserMessage(content=task))
            _, meta = await runtime.recorded_invoke(task, rec, "fork", max_steps=max_steps)

        usage = aggregate_usage(new_events)
        write_status(new_dir, "done", {"steps": usage["steps"]})
        if verbose:
            print(f"fork {source_id}@{at} -> {new_dir.name} ({copied} events copied)")
            print(f"{usage['steps']} steps, {usage['tool_calls']} tool calls")
        return RunResult(run_dir=new_dir, steps=usage["steps"], tool_calls=usage["tool_calls"], status="done", meta=usage)
    finally:
        if log_file:
            sys.stdout = old_stdout


def stop_session(run_id: str, verbose: bool = True) -> str:
    run_dir: Path = _resolve_run_dir(run_id)
    if not run_dir.exists():
        if verbose:
            print(f"Error: run '{run_id}' not found")
        return "not_found"
    meta = read_meta(run_dir)
    pid = meta.get("pid")
    if not pid:
        if verbose:
            print("(no PID recorded)")
        return "no_pid"
    try:
        os.kill(pid, signal.SIGTERM)
        write_status(run_dir, "stopped", meta)
        if verbose:
            print(f"✅ stopped PID {pid}")
        return f"stopped_pid:{pid}"
    except ProcessLookupError:
        write_status(run_dir, "stopped (process gone)", meta)
        if verbose:
            print(f"(PID {pid} not running — status updated)")
        return "process_gone"
    except PermissionError:
        if verbose:
            print(f"Error: permission denied to kill PID {pid}")
        return "permission_denied"
