"""运行生命周期：一次运行的事件记录与结果聚合。

run_session / resume_session / fork_session / replay_session
封装完整的 EventRecorder 设置 → 记录 → recorded_invoke → 结果聚合。
不处理 sys.stdout / _Tee / print — 那是 ahr/runner.py 的职责。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from runtime.core.agent import Agent
from runtime.core.mock_llm import MockLLMClient
from runtime.events.schema import SessionInit, UserMessage
from runtime.events.recorder import EventRecorder, load_events, reconstruct_state
from runtime.events.store import (
    RunResult, aggregate_usage, count_lines,
    find_events, new_run_dir, write_meta, write_status,
)
from runtime.tools.builtin.task import set_event_sink


def run_session(
    runtime: Agent,
    task: str,
    run_dir: Optional[Path] = None,
) -> RunResult:
    """执行任务并记录所有事件到磁盘。不处理 stdout 重定向。"""
    if run_dir is None:
        run_dir = new_run_dir()
    events_path: Path = run_dir / "events.jsonl"

    llm = getattr(runtime, "llm", None)
    model_name: str = getattr(llm, "model_name", "") if llm else ""
    write_meta(run_dir, {"run_id": run_dir.name, "model": model_name,
                          "events": 0, "prompt_tokens": 0, "completion_tokens": 0,
                          "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})

    with EventRecorder(str(events_path), flush_interval=5) as rec:
        set_event_sink(
            lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main")))
        rec.record(SessionInit(system_prompt=getattr(runtime, "system_prompt", ""),
                                tools=[t.name for t in getattr(runtime, "tools", [])], model=model_name))
        rec.record(UserMessage(content=task))
        _, meta = asyncio.run(runtime.recorded_invoke(task, rec, run_dir=run_dir))

    meta.update(aggregate_usage(events_path))
    write_status(run_dir, "done", meta)
    return RunResult(run_dir=run_dir, events=meta["events"],
                     tool_calls=meta["tool_calls"], status="done", meta=meta)


def resume_session(
    runtime: Agent,
    events_path: Path,
    run_dir: Path,
    task: str = "",
    mock_llm: object = None,
) -> RunResult:
    """从现有事件文件继续运行。"""
    all_events = load_events(str(events_path))
    session = reconstruct_state(all_events)
    messages, state = session.messages, session.state
    pending_tc = session.pending_tool_calls

    if pending_tc:
        for msg in reversed(messages):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                msg.tool_calls = [tc for tc in msg.tool_calls
                                  if not any(ptc["id"] == tc.get("id") for ptc in pending_tc)]
                break

    rt = runtime
    if mock_llm:
        from runtime.factory import build_runtime
        rt = build_runtime(llm_override=mock_llm)
    rt._sessions["main"] = {"messages": messages, "state": state}

    with EventRecorder(str(events_path), flush_interval=5) as rec:
        set_event_sink(
            lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main")))
        if task:
            rec.record(UserMessage(content=task))
        _, meta = asyncio.run(rt.recorded_invoke(task or "continue", rec, run_dir=run_dir, thread_id="main"))

    rec.flush()
    actual = count_lines(events_path)
    usage = aggregate_usage(events_path)
    write_status(run_dir, "done", {"events": actual, "tool_calls": usage["tool_calls"],
                   "prompt_tokens": usage["prompt_tokens"],
                   "completion_tokens": usage["completion_tokens"],
                   "cache_rate": usage["cache_rate"], "cost": usage["cost"]})
    return RunResult(run_dir=run_dir, events=actual, tool_calls=usage["tool_calls"], status="done", meta=meta)


def fork_session(
    runtime: Agent,
    source_path: Path,
    at: str,
    task: str,
) -> RunResult:
    """从历史事件分支出一条新运行。"""
    events_path = find_events(source_path)
    all_events = load_events(str(events_path))
    thread_id, seq_str = at.split(":")
    fork_seq = int(seq_str)
    session = reconstruct_state(all_events, thread_id=thread_id, up_to_seq=fork_seq)
    messages, state = session.messages, session.state

    new_dir = new_run_dir()
    new_events = new_dir / "events.jsonl"
    write_meta(new_dir, {"run_id": new_dir.name, "model": state.get("model", ""),
                          "parent": source_path.name, "fork_at": {thread_id: fork_seq}})
    copied = 0
    with open(new_events, "w") as f:
        for e in all_events:
            if e.get("thread_id") != thread_id:
                continue
            if e.get("seq", 0) >= fork_seq:
                break
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            copied += 1

    runtime._sessions["fork"] = {"messages": messages, "state": state}

    with EventRecorder(str(new_events), flush_interval=5) as rec:
        set_event_sink(
            lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main")))
        rec.record(UserMessage(content=task))
        _, meta = asyncio.run(runtime.recorded_invoke(task, rec, "fork"))

    actual = count_lines(new_events)
    write_status(new_dir, "done", {"events": actual})
    return RunResult(run_dir=new_dir, events=actual, tool_calls=meta["tool_calls"], status="done", meta=meta)


def replay_session(
    source_path: Path,
    up_to_seq: Optional[int] = None,
) -> RunResult:
    """确定性重放：从事件文件读入 MockLLMClient，逐线程重放。"""
    events_path = find_events(Path(source_path))
    all_events = load_events(str(events_path))
    thread_seqs: dict[str, int] = {}
    for e in all_events:
        tid = e.get("thread_id", "main")
        seq = e.get("seq", 0)
        thread_seqs[tid] = max(thread_seqs.get(tid, 0), seq)

    run_dir = events_path.parent
    total = 0
    for tid, max_seq in sorted(thread_seqs.items()):
        mock = MockLLMClient.from_events(all_events, thread_id=tid)
        from runtime.factory import build_runtime
        runtime = build_runtime(llm_override=mock)
        session = reconstruct_state(all_events, thread_id=tid, up_to_seq=up_to_seq)
        runtime._sessions[tid] = {"messages": session.messages, "state": session.state}

        async def _count():
            c = 0
            async for _ in runtime.astream_events("", tid):
                c += 1
            return c
        total += asyncio.run(_count())

    return RunResult(run_dir=run_dir, status="replay_done", meta={"replayed_steps": total})
