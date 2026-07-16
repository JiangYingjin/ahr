"""ahr run — CLI 执行入口。"""
from __future__ import annotations

import sys
from argparse import Namespace
from multiprocessing import Process
from pathlib import Path
from typing import Optional

from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session
from runtime.events.store import RunResult, new_run_dir, find_events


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
    tee = _Tee(run_dir / "run.log")
    old = sys.stdout
    sys.stdout = tee
    try:
        return run_session(runtime, task, run_dir, verbose=True)
    finally:
        sys.stdout = old


def _run_background(task: str, mode: str) -> RunResult:
    run_dir = new_run_dir()
    p = Process(target=_bg_worker, args=(task, str(run_dir), mode))
    p.start()
    print(f"[background] PID: {p.pid}")
    return RunResult(run_dir=run_dir, status="bg")


def _bg_worker(task: str, run_dir_str: str, mode: str) -> None:
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session
    run_dir = Path(run_dir_str)
    runtime = build_runtime(mode=mode)
    run_session(runtime, task, run_dir, verbose=False)


def _resolve_run_dir(path_or_id: str) -> Path | None:
    p = Path(path_or_id)
    if not p.exists():
        from runtime.events.store import LOG_DIR
        p = LOG_DIR / path_or_id
    return p if p.exists() else None


def cmd_run(args: Namespace):
    mode = getattr(args, "mode", "yolo")
    runtime = build_runtime(mode=mode)

    if args.resume:
        run_dir = _resolve_run_dir(args.resume)
        if not run_dir:
            print(f"  Error: run '{args.resume}' not found")
            return
        tee = _Tee(run_dir / "run.log", append=True)
        old = sys.stdout
        sys.stdout = tee
        try:
            resume_session(runtime, find_events(run_dir), run_dir, args.task or "", verbose=True)
        finally:
            sys.stdout = old
        return
    if args.fork:
        fork_session(runtime, Path(args.fork), args.at, args.task or "", verbose=True)
        return
    if args.bg:
        _run_background(args.task, mode)
        return
    _run_foreground(runtime, args.task)
