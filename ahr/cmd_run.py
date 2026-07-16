"""ahr run — CLI 执行入口。"""
from __future__ import annotations

from argparse import Namespace
from multiprocessing import Process
from pathlib import Path

from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session
from runtime.events.store import new_run_dir, find_events, resolve_run_dir


def _bg_worker(task: str, run_dir_str: str, mode: str) -> None:
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session
    run_session(build_runtime(mode=mode), task, Path(run_dir_str), verbose=False, log_file=True)


def cmd_run(args: Namespace):
    mode = getattr(args, "mode", "yolo")
    runtime = build_runtime(mode=mode)

    if args.resume:
        run_dir = resolve_run_dir(args.resume)
        if not run_dir:
            print(f"  Error: run '{args.resume}' not found")
            return
        resume_session(runtime, find_events(run_dir), run_dir, args.task or "", verbose=True, log_file=True)
        return
    if args.fork:
        fork_session(runtime, Path(args.fork), args.at, args.task or "", verbose=True, log_file=True)
        return
    if args.bg:
        run_dir = new_run_dir()
        p = Process(target=_bg_worker, args=(args.task, str(run_dir), mode))
        p.start()
        print(f"[background] PID: {p.pid}")
        return
    run_session(runtime, args.task, verbose=True, log_file=True)
