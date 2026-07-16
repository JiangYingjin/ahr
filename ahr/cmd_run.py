"""ahr run — CLI 执行入口。"""
from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session
from runtime.events.store import new_run_dir, find_events, resolve_run_dir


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
        pid = os.fork()
        if pid == 0:
            run_session(build_runtime(mode=mode), args.task, run_dir, verbose=False, log_file=True)
            os._exit(0)
        print(f"[background] PID: {pid}")
        return
    run_session(runtime, args.task, verbose=True, log_file=True)
