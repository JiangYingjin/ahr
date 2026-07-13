"""ahr resume — 恢复执行，委托给 AgentRunner。"""
from __future__ import annotations

from pathlib import Path

from ahr.core.runner import AgentRunner
from ahr.utils.meta import LOG_DIR, find_events


def cmd_resume(args):
    run_dir = LOG_DIR / args.run_id if not args.run_id.startswith("/") else Path(args.run_id)
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return
    runner = AgentRunner()
    runner.resume(find_events(run_dir), run_dir, args.task or "")
