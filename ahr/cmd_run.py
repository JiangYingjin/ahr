"""ahr run / resume — CLI 执行入口。"""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from multiprocessing import Process
from pathlib import Path
from typing import Optional

from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session
from runtime.events.store import RunResult, new_run_dir, find_events, LOG_DIR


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


def _run_foreground(runtime, task: str, run_dir: Optional[Path] = None) -> RunResult:
    if run_dir is None:
        run_dir = new_run_dir()
    print(f"  run:   {run_dir.name}", file=sys.__stdout__)
    print(f"  pid:   {os.getpid()}", file=sys.__stdout__)
    print(f"  jsonl: {run_dir / 'events.jsonl'}", file=sys.__stdout__)
    print(f"  log:   {run_dir / 'run.log'}", file=sys.__stdout__)
    print(file=sys.__stdout__)
    tee = _Tee(run_dir / "run.log")
    old = sys.stdout
    sys.stdout = tee
    try:
        return run_session(runtime, task, run_dir)
    finally:
        sys.stdout = old


def _run_background(task: str, mode: str) -> RunResult:
    run_dir = new_run_dir()
    p = Process(target=_bg_worker, args=(task, str(run_dir), mode))
    p.start()
    print(f"[background] PID: {p.pid}")
    print(f"  run:   {run_dir}")
    print(f"  log:   {run_dir / 'run.log'}")
    print(f"  jsonl: {run_dir / 'events.jsonl'}")
    return RunResult(run_dir=run_dir, status="bg")


def _resume_task(runtime, events_path: Path, run_dir: Path, task: str = "", mock_llm=None) -> RunResult:
    tee = _Tee(run_dir / "run.log", append=True)
    old = sys.stdout
    sys.stdout = tee
    try:
        return resume_session(runtime, events_path, run_dir, task, mock_llm)
    finally:
        sys.stdout = old


def _bg_worker(task: str, run_dir_str: str, mode: str) -> None:
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session
    run_dir = Path(run_dir_str)
    runtime = build_runtime(mode=mode)
    run_session(runtime, task, run_dir)


def cmd_run(args: Namespace):
    mode = getattr(args, "mode", "yolo")
    runtime = build_runtime(mode=mode)

    if args.resume:
        run_dir = Path(args.resume)
        _resume_task(runtime, find_events(run_dir), run_dir, args.task or "")
        return
    if args.fork:
        from runtime.events.runs import fork_session
        fork_session(runtime, Path(args.fork), args.at, args.task or "")
        return
    if args.bg:
        _run_background(args.task, mode)
        return
    if getattr(args, "record", None):
        from runtime.core.types import StopToken
        import signal as _sig
        events_path = Path(args.record)
        run_dir = events_path.parent
        stop = StopToken()
        _sig.signal(_sig.SIGTERM, lambda s, f: (stop.stop(), __import__("sys").exit(128 + s))[0])
        _run_foreground(runtime, args.task, run_dir)
        return
    _run_foreground(runtime, args.task)


def cmd_resume(args):
    path = args.run_id
    run_dir = path if path.startswith("/") else LOG_DIR / path
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return
    runtime = build_runtime()
    _resume_task(runtime, find_events(run_dir), run_dir, args.task or "")
