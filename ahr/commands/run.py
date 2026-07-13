"""ahr run — 事件溯源的执行：记录、恢复、分支、重放。

委托给 ahr.core.runner.AgentRunner。"""
from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

from ahr.core.runner import AgentRunner
from ahr.utils.meta import LOG_DIR, find_events, count_lines, new_run_dir, write_meta, write_status
from harness.core.types import StopToken
from harness.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone


def cmd_run(args: Namespace):
    """运行命令主入口：委托给 AgentRunner。"""
    runner = AgentRunner(mode=getattr(args, "mode", "yolo"))

    if args.replay:
        runner.replay(Path(args.replay))
        return

    if args.resume:
        run_dir = Path(args.resume)
        runner.resume(find_events(run_dir), run_dir, args.task or "")
        return

    if args.fork:
        runner.fork(Path(args.fork), args.at, args.task or "")
        return

    if args.bg:
        runner.run(args.task, bg=True)
        return

    # --record path: subprocess for background jobs
    if getattr(args, "record", None):
        events_path = Path(args.record)
        run_dir = events_path.parent
        stop = StopToken()
        import signal as _sig
        _sig.signal(_sig.SIGTERM, lambda s, f: (stop.stop(), __import__("sys").exit(128 + s))[0])
        runner.run(args.task, run_dir=run_dir, events_path=events_path)
        return

    runner.run(args.task)


# 保留导出供 resume.py 使用
__all__ = ["count_lines", "find_events", "new_run_dir",
           "write_meta", "write_status", "LOG_DIR"]
