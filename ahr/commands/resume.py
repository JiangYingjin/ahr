"""ahr resume — inject a user message into a run and continue."""

import asyncio
import os
import sys
from pathlib import Path

from ahr.events.schema import UserMessage
from ahr.events.recorder import EventRecorder, load_events, reconstruct_state
from ahr.factory import build_runtime
from ahr.commands.run import _find_events, _run_and_record, _write_status


LOG_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def cmd_resume(args):
    run_dir = LOG_DIR / args.run_id if not args.run_id.startswith("/") else Path(args.run_id)
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return

    events_path = _find_events(run_dir)
    events = load_events(str(events_path))
    messages, state = reconstruct_state(events)

    runtime = build_runtime()
    tid = f"resume_{args.run_id[:12]}"
    runtime._sessions[tid] = {"messages": messages, "state": state}

    task = args.task or ""
    if task:
        print(f"  resume {args.run_id}  step={state.get('step_count',0)}  msg=\"{task}\"")
    else:
        print(f"  resume {args.run_id}  step={state.get('step_count',0)}  (continue)")

    with EventRecorder(str(events_path), flush_interval=5) as rec:
        if task:
            rec.record(UserMessage(content=task), thread_id="main")
        tee = _Tee(run_dir / "run.log", append=True)
        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            meta = asyncio.run(_run_and_record(runtime, task, rec,
                                               thread_id=tid, run_dir=run_dir))
        finally:
            print()
            sys.stdout = old_stdout
            tee.close()
        _write_status(run_dir, "done", meta)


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
