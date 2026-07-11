"""ahr run — one-shot task execution with JSONL + human-readable log recording."""

import asyncio
import os
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from argparse import Namespace
from pathlib import Path

from ahr.factory import build_runtime
from ahr.events.recorder import EventRecorder
from ahr.events.schema import AgentStart, AgentComplete, AgentError, LLMResponse, ToolCall, ToolResult


LOG_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def _auto_paths() -> tuple[Path, Path]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = secrets.token_hex(2)
    stem = f"run_{ts}_{suffix}"
    return LOG_DIR / f"{stem}.jsonl", LOG_DIR / f"{stem}.log"


class _Tee:
    """Writes to both stdout and a log file simultaneously."""

    def __init__(self, log_path: Path):
        self._orig = sys.stdout
        self._f = open(log_path, "w", encoding="utf-8")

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


def cmd_run(args: Namespace):
    if args.replay:
        _run_replay(args.replay)
        return

    if args.resume:
        _run_resume(args.resume, args.task)
        return

    if args.bg:
        jsonl_path, log_path = _auto_paths()
        proc = subprocess.Popen(
            [sys.executable, "-m", "ahr", "run", args.task, "--record", str(jsonl_path)],
            stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        print(f"[background] PID: {proc.pid}")
        print(f"  📄 log:    {log_path}")
        print(f"  📊 jsonl:  {jsonl_path}")
        return

    runtime = build_runtime()
    task = args.task

    if args.record:
        jsonl_path = Path(args.record)
        log_path = jsonl_path.with_suffix(".log")
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        jsonl_path, log_path = _auto_paths()

    tee = _Tee(log_path)
    old_stdout = sys.stdout
    sys.stdout = tee

    rec = EventRecorder(str(jsonl_path))
    try:
        rec.__enter__()
        asyncio.run(_run_async(runtime, task, rec))
    finally:
        rec.__exit__(None, None, None)
        sys.stdout = old_stdout
        tee.close()
        print(f"\n  📄 log:    {log_path}")
        print(f"  📊 jsonl:  {jsonl_path} ({rec.count} events)")


def _run_replay(replay_path: str):
    """Run agent deterministically using recorded LLM responses."""
    from ahr.events.checkpoint import MockChatModel, ReplayRunner
    from ahr.factory import _build_runtime_once

    runner = ReplayRunner(replay_path)
    s = runner.summary()

    print(f"─── REPLAY ───────────────────────────────────────────")
    print(f"  file:     {replay_path}")
    print(f"  llm:      {s['llm_requests']} recorded")
    print(f"  tools:    {s['tool_calls']}")
    print(f"  tokens:   {s['total_tokens']:,}")
    print(f"  cost:     ${s['total_cost']}")
    print(f"  replay:   {runner.mock.replay_count} responses")

    if runner.errors():
        print(f"  ⚠ errors: {len(runner.errors())}")
        for e in runner.errors():
            print(f"    ✗ {e.get('error', '?')}")

    print(f"\n  Tool sequence ({len(runner.tool_sequence())} calls):")
    for tc in runner.tool_sequence()[:20]:
        print(f"    🔧 {tc.get('tool')}(...)")

    if runner.completed():
        print(f"\n  ✅ Run completed successfully")
    print(f"\n  (replay analysis — no actual LLM calls were made)")


def _run_resume(checkpoint_path: str, task: str):
    """Resume from a saved checkpoint and continue execution."""
    from ahr.events.checkpoint import load_checkpoint, save_checkpoint
    from ahr.factory import build_runtime
    from ahr.events.recorder import EventRecorder
    from ahr.events.schema import AgentStart, AgentComplete, AgentError

    runtime = build_runtime()
    messages, state = load_checkpoint(Path(checkpoint_path))

    # Restore session state
    resume_step = state.get("step_count", 0)
    thread_id = f"resume_{Path(checkpoint_path).stem}"
    runtime._sessions[thread_id] = {"messages": messages, "state": state}

    jsonl_path, log_path = _auto_paths()
    tee = _Tee(log_path)
    old_stdout = sys.stdout
    sys.stdout = tee
    rec = EventRecorder(str(jsonl_path))

    print(f"─── RESUME ──────────────────────────────────────────")
    print(f"  checkpoint: {checkpoint_path}")
    print(f"  resumed at: step {resume_step}")
    print(f"  task:       {task}")
    print(f"─────────────────────────────────────────────────────\n")

    try:
        rec.__enter__()
        rec.record(AgentStart(prompt=f"[resume] {task}", session_id=thread_id))
        asyncio.run(_run_async(runtime, task, rec, thread_id=thread_id))
        rec.record(AgentComplete(
            duration_ms=0, steps=resume_step, success=True,
            output_preview="", session_id=thread_id,
        ))
    finally:
        rec.__exit__(None, None, None)
        sys.stdout = old_stdout
        tee.close()
        print(f"\n  📄 log:    {log_path}")
        print(f"  📊 jsonl:  {jsonl_path} ({rec.count} events)")


async def _run_async(runtime, task: str, rec, thread_id: str = "cli_run"):
    t0 = time.perf_counter()
    session_id = runtime._sessions.get(thread_id, {}).get("state", {}).get("task", "run") if hasattr(runtime, '_sessions') else "run"

    if rec:
        rec.record(AgentStart(prompt=task, session_id=session_id))

    print(f"─── TASK ───────────────────────────────────────────────")
    print(f"  {task}")
    print(f"────────────────────────────────────────────────────────\n")

    stream_started = False
    step_count = 0
    total_tokens = 0
    in_reasoning = False

    async for event_type, data in runtime.astream_events(task, recursion_limit=30, thread_id="cli_run"):
        if event_type == "token":
            token, full = data
            if not stream_started:
                print("  ", end="", flush=True)
                stream_started = True
            print(token, end="", flush=True)

        elif event_type == "reasoning":
            if not in_reasoning:
                print("\n  ── reasoning ──", flush=True)
                in_reasoning = True
            print(f"{data}", end="", flush=True)

        elif event_type == "tool_start":
            in_reasoning = False
            tool_name, tool_args = data
            print(f"\n\n  🔧 {tool_name}({tool_args})", flush=True)
            if rec:
                rec.record(ToolCall(tool=tool_name, args=tool_args if isinstance(tool_args, dict) else {"query": str(tool_args)}, session_id=session_id))

        elif event_type == "tool_result":
            tool_name, content = data
            print(f"\n  ✓ → {content[:200]}", flush=True)
            if rec:
                rec.record(ToolResult(tool=tool_name, chars=len(str(content)), success=True, session_id=session_id))

        elif event_type == "llm_response":
            d = data
            if rec:
                rec.record(LLMResponse(
                    content=d.get("content", "")[:200],
                    model=d.get("model", ""),
                    tool_calls=d.get("tool_calls", []),
                    input_tokens=(d.get("usage", {}) or {}).get("input_tokens", 0),
                    output_tokens=(d.get("usage", {}) or {}).get("output_tokens", 0),
                    session_id=session_id,
                ))

        elif event_type == "sub_tool_call":
            tool_name, tool_args = data
            print(f"\n    ⤷ {tool_name}({tool_args})", flush=True)

        elif event_type == "sub_tool_result":
            tool_name, content = data
            print(f"\n    ✓ → {content[:200]}", flush=True)

        elif event_type == "sub_done":
            result = data
            total_tokens += result.total_tokens
            print(f"\n  ⚙ sub-agent done: {result.step_count:,} steps, {result.total_tokens:,} tok", flush=True)

        elif event_type == "sub_error":
            print(f"\n  ⚙ sub-agent error: {data}", flush=True)

        elif event_type == "agent_done":
            text, state = data
            if not stream_started and text.strip():
                print(f"  {text}", flush=True)
            step_count = state.get("step_count", 0) or step_count
            total_tokens = state.get("total_tokens", 0) or total_tokens

        elif event_type == "error":
            print(f"\n  ✗ Error: {data}", flush=True)
            if rec:
                rec.record(AgentError(error=str(data), step=step_count, session_id=session_id))

    elapsed = (time.perf_counter() - t0) * 1000

    if rec:
        rec.record(AgentComplete(
            duration_ms=elapsed, steps=step_count, success=True,
            output_preview="", session_id=session_id,
        ))

    print(f"\n\n─── DONE ──────────────────────────────────────────────")
    print(f"  steps: {step_count:,}  |  tokens: {total_tokens:,}  |  {elapsed:.0f}ms")
    if rec:
        print(f"  recorded: {rec.path} ({rec.count} events)")
    print(f"────────────────────────────────────────────────────────")
