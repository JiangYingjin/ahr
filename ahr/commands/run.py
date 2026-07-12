"""ahr run — Event Sourcing execution: record, resume, fork, replay."""

import asyncio
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ahr.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from ahr.events.recorder import load_events, reconstruct_state, EventRecorder
from ahr.factory import build_runtime

LOG_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))

_run_stop = False


def _count_existing_lines(path: Path) -> int:
    """Count non-empty lines in an existing file, or 0 if missing."""
    if not path.exists():
        return 0
    try:
        return sum(1 for line in open(path) if line.strip())
    except OSError:
        return 0


def _request_stop(signum, frame):
    """Signal handler: set flag + sys.exit() to break through asyncio.gather."""
    global _run_stop
    _run_stop = True
    sys.exit(128 + signum)


signal.signal(signal.SIGTERM, _request_stop)


# ── Status / Meta helpers ──────────────────────────────────────


def _write_status(run_dir: Path, status: str, meta: dict):
    """Write live status line + update meta.json atomically."""
    parts = [status]
    for k in ("events", "tool_calls", "prompt_tokens", "completion_tokens", "cache_read_tokens", "input_tokens", "cache_rate", "cost", "pending"):
        v = meta.get(k)
        if v is not None:
            parts.append(f"{k}={v}")
    (run_dir / "status").write_text("  ".join(parts))
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        current = json.loads(meta_path.read_text())
        current.update(meta)
        current["status"] = status
        # Remove legacy fields
        current.pop("step", None)
        meta_path.write_text(json.dumps(current, ensure_ascii=False))


# ── Path helpers ──────────────────────────────────────────────


def _new_run_dir() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = secrets.token_hex(3)
    path = LOG_DIR / f"run_{ts}_{suffix}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_meta(run_dir: Path, info: dict):
    (run_dir / "meta.json").write_text(
        json.dumps({**info, "created_at": datetime.now().astimezone().isoformat()},
                   ensure_ascii=False)
    )


def _find_events(run_dir: Path) -> Path:
    return run_dir / "events.jsonl" if run_dir.is_dir() else run_dir


# ── CLI ────────────────────────────────────────────────────────


def cmd_run(args: Namespace):
    if args.replay:
        _cmd_replay(args.replay)
        return

    if args.resume:
        _cmd_resume(Path(args.resume), args.task)
        return

    if args.fork:
        _cmd_fork(args.fork, args.at, args.task)
        return

    if args.bg:
        mode = getattr(args, "mode", "yolo")
        run_dir = _new_run_dir()
        events_path = run_dir / "events.jsonl"
        proc = subprocess.Popen(
            [sys.executable, "-m", "ahr", "run", args.task, "--record", str(events_path), "--mode", mode],
            stdout=open(run_dir / "run.log", "w"), stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        _write_meta(run_dir, {"run_id": run_dir.name, "model": os.environ.get("MODEL_NAME", ""), "pid": proc.pid,
                               "events": 0, "prompt_tokens": 0, "completion_tokens": 0, "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})
        print(f"[background] PID: {proc.pid}")
        print(f"  run:   {run_dir}")
        print(f"  log:   {run_dir / 'run.log'}")
        print(f"  jsonl: {events_path}")
        return

    _cmd_run(args)


def _cmd_run(args: Namespace, run_dir: Optional[Path] = None):
    """Normal execution — create new run or continue in existing dir."""
    mode = getattr(args, "mode", "yolo")
    runtime = build_runtime(mode=mode)
    task = args.task

    if args.record:
        events_path = Path(args.record)
        run_dir = events_path.parent
    elif run_dir:
        events_path = run_dir / "events.jsonl"
    else:
        run_dir = _new_run_dir()
        events_path = run_dir / "events.jsonl"
        _write_meta(run_dir, {"run_id": run_dir.name, "model": os.environ.get("MODEL_NAME", ""),
                               "events": 0, "prompt_tokens": 0, "completion_tokens": 0,
                               "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})

    # Update model from the actual LLM (env var fallback is often empty)
    llm = getattr(runtime, "llm", None)
    real_model = getattr(llm, "model_name", "") if llm else ""
    if real_model:
        meta_path = run_dir / "meta.json"
        if meta_path.exists():
            try:
                m = json.loads(meta_path.read_text())
                m["model"] = real_model
                meta_path.write_text(json.dumps(m, ensure_ascii=False))
            except (json.JSONDecodeError, OSError):
                pass

    tee = _Tee(run_dir / "run.log")

    # Print paths before tee redirect so they always reach terminal
    print(f"  run:   {run_dir.name}", file=sys.__stdout__)
    print(f"  pid:   {os.getpid()}", file=sys.__stdout__)
    print(f"  jsonl: {events_path}", file=sys.__stdout__)
    print(f"  log:   {run_dir / 'run.log'}", file=sys.__stdout__)
    print(file=sys.__stdout__)

    with EventRecorder(str(events_path), flush_interval=5) as rec:
        # Wire EventRecorder to SubagentRuntime for per-thread subagent events
        sub = getattr(runtime, "subagent_runtime", None)
        if sub:
            sub.event_sink = lambda tid, d: rec.record_raw(d.get("type", "?"), d, thread_id=tid)

        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            llm = runtime.llm
            model = getattr(llm, "model_name", os.environ.get("MODEL_NAME", ""))
            rec.record(SessionInit(
                system_prompt=getattr(runtime, "system_prompt", ""),
                tools=[t.name for t in getattr(runtime, "tools", [])],
                model=model,
            ))
            rec.record(UserMessage(content=task))
            print(f"  task:   {task}")
            print(f"  model:  {model}")
            meta = asyncio.run(_run_and_record(runtime, task, rec, run_dir=run_dir))
            rec.record(AgentDone(
                steps=0,
                total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
                tool_calls=meta["tool_calls"],
            ))
            meta["cost"] = meta.get("cost", 0)
        finally:
            print()
            sys.stdout = old_stdout

    # with block exited — file flushed, all events on disk
    meta["events"] = _count_existing_lines(events_path)
    for k in ("step",):
        meta.pop(k, None)
    _write_status(run_dir, "done", meta)

    print(f"  done:  {rec.count} events recorded", file=sys.__stdout__)


def _cmd_resume(run_dir: Path, task: str):
    """Resume execution in the same run directory."""
    events_path = _find_events(run_dir)
    all_events = load_events(str(events_path))
    messages, state, _ = reconstruct_state(all_events)
    runtime = build_runtime()
    thread_id = "resume"
    runtime._sessions[thread_id] = {"messages": messages, "state": state}

    print(f"  resume {run_dir.name} at step {state['step_count']}")
    tee = _Tee(run_dir / "run.log", append=True)
    with EventRecorder(str(events_path), flush_interval=5) as rec:
        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            if task:
                rec.record(UserMessage(content=task))
            step_count = asyncio.run(_run_and_record(runtime, task or "continue", rec, thread_id))
            rec.record(AgentDone(
                steps=step_count + state.get("step_count", 0),
                tool_calls=_last_tool_calls(runtime) + state.get("tool_calls", 0),
                total_tokens=_last_tokens(runtime) + state.get("total_tokens", 0),
            ))
        finally:
            print()
            sys.stdout = old_stdout
    print(f"  +{rec.count} events → {events_path}")


def _cmd_fork(source_path: Path, at: str, task: str):
    """Fork from a specific (thread_id, seq) into a new run."""
    events_path = _find_events(source_path)
    all_events = load_events(str(events_path))

    thread_id, seq_str = at.split(":")
    fork_seq = int(seq_str)
    messages, state, _ = reconstruct_state(all_events, thread_id=thread_id, up_to_seq=fork_seq)

    new_dir = _new_run_dir()
    new_events = new_dir / "events.jsonl"
    _write_meta(new_dir, {
        "run_id": new_dir.name,
        "model": state.get("model", ""),
        "parent": source_path.name,
        "fork_at": {thread_id: fork_seq},
    })

    # Copy events up to fork point
    copied = 0
    with open(new_events, "w") as f:
        for e in all_events:
            if e.get("thread_id", "main") == thread_id and e.get("seq", 0) >= fork_seq:
                break
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            copied += 1

    runtime = build_runtime()
    runtime._sessions["fork"] = {"messages": messages, "state": state}

    print(f"  fork from {source_path.name}:{at} ({copied} events copied)")
    print(f"  new run: {new_dir}")

    tee = _Tee(new_dir / "run.log")

    with EventRecorder(str(new_events)) as rec:
        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            rec.record(UserMessage(content=task))
            step_count = asyncio.run(_run_and_record(runtime, task, rec, "fork"))
            rec.record(AgentDone(
                steps=step_count + state.get("step_count", 0),
                tool_calls=_last_tool_calls(runtime) + state.get("tool_calls", 0),
                total_tokens=_last_tokens(runtime) + state.get("total_tokens", 0),
            ))
        finally:
            print()
            sys.stdout = old_stdout
    print(f"  {rec.count} events → {new_events}")


def _cmd_replay(replay_path: str):
    from ahr.events.checkpoint import MockChatModel
    from ahr.events.recorder import load_events
    from ahr.factory import build_runtime

    events = load_events(str(_find_events(Path(replay_path))))
    llm = MockChatModel.from_events(events)
    runtime = build_runtime(llm_override=llm)
    target_events = [e for e in events if e.get("type") == "user_message"]
    task = target_events[-1].get("content", "(replay)") if target_events else "(replay)"

    print(f"  replay {Path(replay_path).name}: {llm.replay_count} LLM calls (mocked)")
    _cmd_run(Namespace(task=task, record="", replay="", resume="", fork="", at="", bg=False, mode="yolo"),
             run_dir=Path(replay_path).parent if Path(replay_path).is_file() else Path(replay_path))


# ── Execution ──────────────────────────────────────────────────


class _Tee:
    def __init__(self, log_path: Path, append: bool = False):
        self._orig = sys.stdout
        self._f = open(log_path, "a" if append else "w", encoding="utf-8")

    def write(self, text: str):
        self._orig.write(text)
        self._orig.flush()
        self._f.write(text)
        self._f.flush()

    def flush(self):
        self._orig.flush()
        self._f.flush()

    def close(self):
        self._f.close()


def _last_tokens(runtime) -> int:
    llm = getattr(runtime, "llm", None)
    if llm and hasattr(llm, "_last_usage"):
        u = llm._last_usage
        return u.get("input_tokens", 0) + u.get("completion_tokens", 0)
    return 0


def _last_tool_calls(runtime) -> int:
    s = getattr(runtime, "_sessions", None)
    if s and "cli_run" in s:
        return len(s["cli_run"]["state"].get("tool_results", []))
    # fallback: count from astream events
    return 0


async def _run_and_record(runtime, task: str, rec: EventRecorder,
                          thread_id: str = "cli_run", run_dir: Optional[Path] = None) -> dict:
    """Run astream_events and record tool calls + results."""

    import time
    step_count = 0
    tool_count = 0
    tool_ids: dict[str, int] = {}
    tool_args: dict[str, str] = {}
    in_reasoning = False
    stream_started = False
    meta = {"events": 0, "tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "cost": 0}

    async for event_type, data in runtime.astream_events(task, thread_id=thread_id):
        if _run_stop:
            break
        if event_type == "token":
            if in_reasoning:
                print("", flush=True)
                in_reasoning = False
            token, full = data
            if not stream_started:
                print("  ", end="", flush=True)
                stream_started = True
            print(token, end="", flush=True)

        elif event_type == "reasoning":
            if not in_reasoning:
                print("\n  🧠 ", end="", flush=True)
                in_reasoning = True
            print(f"{data}", end="", flush=True)

        elif event_type == "tool_start":
            if in_reasoning:
                print("", flush=True)
                in_reasoning = False
            tool_name, tool_args_data = data[:2]
            call_id = data[2] if len(data) >= 3 else ""
            tool_count += 1
            if call_id:
                tool_ids[call_id] = tool_count
                args_str = ", ".join(f"{k}={v!r}" for k, v in (tool_args_data or {}).items())
                tool_args[call_id] = args_str
            else:
                args_str = ""
            print(f"\n\n  🔧 [{tool_count}] {tool_name}({args_str})", flush=True)

        elif event_type == "tool_result":
            tool_name, content = data[:2]
            call_id = data[2] if len(data) >= 3 else ""
            n = tool_ids.pop(call_id, tool_count) if call_id else tool_count
            args_str = tool_args.pop(call_id, "") if call_id else ""
            s = str(content)[:200].rstrip()
            print(f"\n  ✅ [{n}] {tool_name}({args_str})", flush=True)
            for line in s.splitlines():
                print(f"     {line}", flush=True)
            if rec:
                rec.record(ToolResult(
                    content=str(content),
                    tool=tool_name,
                    tool_call_id=call_id,
                    success=not str(content).startswith("Error"),
                ))
            meta["tool_calls"] += 1
            if run_dir:
                _write_status(run_dir, "running", meta)

        elif event_type == "llm_response":
            d = data
            if rec:
                rec.record(LLMResponse(
                    content=d.get("content", ""),
                    tool_calls=d.get("tool_calls", []),
                    usage=d.get("usage", {}),
                    model=d.get("model", ""),
                ))
                # Flush immediately so llm_response is on disk before any
                # concurrent tool execution writes worker events
                if d.get("tool_calls"):
                    rec.flush()
            step_count += 1
            usage = d.get("usage", {}) or {}
            meta["step"] = step_count
            u = d.get("usage", {}) or {}
            pt = u.get("prompt_tokens", 0) or u.get("input_tokens", 0)
            ct = u.get("completion_tokens", 0) or u.get("output_tokens", 0)
            cr = u.get("cache_read_tokens", 0)
            meta["prompt_tokens"] += pt
            meta["completion_tokens"] += ct
            meta["cache_read_tokens"] += cr
            meta["input_tokens"] = meta["prompt_tokens"] - meta["cache_read_tokens"]
            meta["cache_rate"] = round(meta["cache_read_tokens"] / meta["prompt_tokens"], 4) if meta["prompt_tokens"] else 0
            cd = u.get("cost_details", {}) or {}
            meta["cost"] = meta.get("cost", 0) + cd.get("upstream_inference_cost", 0)
            if run_dir:
                _write_status(run_dir, "running", meta)
            if run_dir:
                _write_status(run_dir, "running", meta)

    return meta
