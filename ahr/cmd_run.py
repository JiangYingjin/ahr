"""ahr run — CLI 执行入口。"""
from __future__ import annotations

import asyncio
import multiprocessing
from argparse import Namespace
from pathlib import Path

from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session
from runtime.events.store import new_run_dir, find_events, resolve_run_dir
from runtime.core.llm import ConfigurationError


def _bg_run(mode: str, task: str, run_dir: Path) -> None:
    asyncio.run(run_session(build_runtime(mode=mode), task, run_dir, verbose=False, log_file=True))


def cmd_run(args: Namespace) -> None:
    try:
        mode = getattr(args, "mode", "yolo")
        run_id: str | None = getattr(args, "run_id", None)
        runtime = build_runtime(mode=mode)

        if args.resume:
            run_dir = resolve_run_dir(args.resume)
            if not run_dir:
                print(f"  Error: run '{args.resume}' not found")
                return
            asyncio.run(resume_session(runtime, find_events(run_dir), run_dir, args.task or "", verbose=True, log_file=True))
            return
        if args.fork:
            asyncio.run(fork_session(runtime, Path(args.fork), args.at, args.task or "", verbose=True, log_file=True))
            return
        if args.bg:
            run_dir = new_run_dir(run_id)
            p = multiprocessing.Process(target=_bg_run, args=(mode, args.task, run_dir))
            p.start()
            print(f"[background] PID: {p.pid}")
            return
        asyncio.run(run_session(runtime, args.task, new_run_dir(run_id), verbose=True, log_file=True))
    except ConfigurationError as exc:
        print(f"  Configuration Error: {exc}")
    except (ConnectionError, TimeoutError) as exc:
        print(f"  Network Error: {exc}")
