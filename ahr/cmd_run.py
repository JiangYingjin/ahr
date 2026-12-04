"""ahr run — CLI 执行入口。"""
from __future__ import annotations

import asyncio
import multiprocessing
from argparse import Namespace

from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session
from runtime.events.store import new_run_dir, resolve_run_dir
from runtime.core.llm import ConfigurationError


def _bg_run(mode: str, task: str, run_id: str, max_steps: int) -> None:
    asyncio.run(run_session(build_runtime(mode=mode), task, run_id, verbose=False, log_file=True, max_steps=max_steps))


def cmd_run(args: Namespace) -> None:
    try:
        mode = getattr(args, "mode", "yolo")
        run_id: str | None = getattr(args, "run_id", None)
        runtime = build_runtime(mode=mode)
        max_steps = getattr(args, "max_steps", None) or getattr(runtime, "max_steps_hint", None) or 25

        if args.resume:
            run_dir = resolve_run_dir(args.resume)
            if not run_dir:
                print(f"  Error: run '{args.resume}' not found")
                return
            asyncio.run(resume_session(runtime, run_dir.name, args.task or "", verbose=True, log_file=True, max_steps=max_steps))
            return
        if args.fork:
            source_dir = resolve_run_dir(args.fork)
            if not source_dir:
                print(f"  Error: run '{args.fork}' not found")
                return
            asyncio.run(fork_session(runtime, source_dir.name, args.at, args.task or "", verbose=True, log_file=True, max_steps=max_steps))
            return
        if args.bg:
            p = multiprocessing.Process(target=_bg_run, args=(mode, args.task, new_run_dir(run_id).name, max_steps))
            p.start()
            print(f"[background] PID: {p.pid}")
            return
        asyncio.run(run_session(runtime, args.task, run_id, verbose=True, log_file=True, max_steps=max_steps))
    except ConfigurationError as exc:
        print(f"  Configuration Error: {exc}")
    except (ConnectionError, TimeoutError) as exc:
        print(f"  Network Error: {exc}")
