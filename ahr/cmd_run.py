"""ahr run / resume — 事件溯源的执行：记录、恢复、分支、重放。

委托给 ahr.runner.AgentRunner。"""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from ahr.runner import AgentRunner
from runtime.events.store import LOG_DIR, find_events


def cmd_run(args: Namespace):
    runner = AgentRunner(mode=getattr(args, "mode", "yolo"))
    if args.replay:
        runner.replay(Path(args.replay))
        return
    if args.resume:
        run_dir = Path(args.resume)
        runner.resume(find_events(run_dir), run_dir, args.task or "")
        return
    if args.fork:
        from runtime.events.runs import fork_session
        fork_session(runner.runtime, Path(args.fork), args.at, args.task or "")
        return
    if args.bg:
        runner.run(args.task, bg=True)
        return
    if getattr(args, "record", None):
        from runtime.core.types import StopToken
        import signal as _sig
        events_path = Path(args.record)
        run_dir = events_path.parent
        stop = StopToken()
        _sig.signal(_sig.SIGTERM, lambda s, f: (stop.stop(), __import__("sys").exit(128 + s))[0])
        runner.run(args.task, run_dir=run_dir, events_path=events_path)
        return
    runner.run(args.task)


def cmd_resume(args):
    run_dir = LOG_DIR / args.run_id if not args.run_id.startswith("/") else Path(args.run_id)
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return
    runner = AgentRunner()
    runner.resume(find_events(run_dir), run_dir, args.task or "")
