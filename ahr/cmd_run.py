"""ahr run — CLI 执行入口。"""
from __future__ import annotations

import sys
from argparse import Namespace
from multiprocessing import Process
from pathlib import Path
from typing import Optional

from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session
from runtime.events.store import new_run_dir, find_events, resolve_run_dir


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


def _run_task(runtime, task: str, mode: str, run_dir: Optional[Path] = None, bg: bool = False) -> None:
    if run_dir is None:
        run_dir = new_run_dir()
    if bg:
        p = Process(target=_bg_worker, args=(task, str(run_dir), mode))
        p.start()
        print(f"[background] PID: {p.pid}")
        return
    tee = _Tee(run_dir / "run.log")
    old = sys.stdout
    sys.stdout = tee
    try:
        run_session(runtime, task, run_dir, verbose=True)
    finally:
        sys.stdout = old


def _bg_worker(task: str, run_dir_str: str, mode: str) -> None:
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session
    run_dir = Path(run_dir_str)
    tee = _Tee(run_dir / "run.log")
    old, sys.stdout = sys.stdout, tee
    try:
        runtime = build_runtime(mode=mode)
        run_session(runtime, task, run_dir, verbose=False)
    finally:
        sys.stdout = old
        tee.close()


def _resume_task(runtime, events_path: Path, run_dir: Path, task: str) -> None:
    tee = _Tee(run_dir / "run.log", append=True)
    old = sys.stdout
    sys.stdout = tee
    try:
        resume_session(runtime, events_path, run_dir, task, verbose=True)
    finally:
        sys.stdout = old


def cmd_run(args: Namespace):
    mode = getattr(args, "mode", "yolo")
    runtime = build_runtime(mode=mode)

    if args.resume:
        run_dir = resolve_run_dir(args.resume)
        if not run_dir:
            print(f"  Error: run '{args.resume}' not found")
            return
        _resume_task(runtime, find_events(run_dir), run_dir, args.task or "")
        return
    if args.fork:
        fork_session(runtime, Path(args.fork), args.at, args.task or "", verbose=True)
        return
    _run_task(runtime, args.task, mode, bg=args.bg)
