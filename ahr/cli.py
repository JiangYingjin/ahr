"""CLI entry point for ahr."""

import argparse
import sys

from ahr.commands.run import cmd_run
from ahr.commands.ps import cmd_ps
from ahr.commands.tui import cmd_tui
from ahr.commands.debug import cmd_debug
from ahr.commands.stop import cmd_stop
from ahr.commands.resume import cmd_resume
from ahr.commands.approve import cmd_approve
from ahr.commands.reject import cmd_reject
from ahr.commands.show import cmd_show


def main():
    parser = argparse.ArgumentParser(description="Agent Harness Runtime")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="One-shot task execution")
    run_p.add_argument("task", nargs="?", default="", help="Task description")
    run_p.add_argument("--record", help="Custom events.jsonl path")
    run_p.add_argument("--replay", help="Replay from a run directory or JSONL")
    run_p.add_argument("--resume", help="Resume from a run directory")
    run_p.add_argument("--fork", help="Fork from a run directory")
    run_p.add_argument("--at", default="main:0", help="Fork point thread_id:seq (default main:0)")
    run_p.add_argument("--bg", action="store_true", help="Run in background")
    run_p.add_argument("--mode", choices=["yolo", "plan", "ask"], default="yolo",
                       help="yolo=full auto, plan=read-only, ask=approve write/exec")

    sub.add_parser("tui", help="Interactive TUI (experimental, feature-frozen)")

    sub.add_parser("ps", help="List runs with live status")

    approve_p = sub.add_parser("approve", help="Approve/reject pending tool calls")
    approve_p.add_argument("run_id", help="Run directory name")
    approve_p.add_argument("--id", help="Index or comma-separated indices (e.g. 1,3,5)")
    approve_p.add_argument("--feedback", help="Optional feedback message")

    reject_p = sub.add_parser("reject", help="Reject pending tool calls")
    reject_p.add_argument("run_id", help="Run directory name")
    reject_p.add_argument("--id", help="Index or comma-separated indices")
    reject_p.add_argument("--feedback", help="Optional feedback message")

    show_p = sub.add_parser("show", help="Detailed view of a single run")
    show_p.add_argument("run_id", help="Run directory name")

    stop_p = sub.add_parser("stop", help="Stop a running run")
    stop_p.add_argument("run_id", help="Run directory name")

    resume_p = sub.add_parser("resume", help="Continue a run (optionally with a new instruction)")
    resume_p.add_argument("run_id", help="Run directory name")
    resume_p.add_argument("task", nargs="?", default="", help="Optional user message")

    debug_p = sub.add_parser("debug", help="Inspect runtime internals")
    debug_p.add_argument("sub", choices=["tools", "mcp", "model", "runtime"],
                         help="What to inspect")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "tui":
        cmd_tui()
    elif args.command == "ps":
        cmd_ps(args)
    elif args.command == "approve":
        cmd_approve(args)
    elif args.command == "reject":
        cmd_reject(args)
    elif args.command == "show":
        cmd_show(args)
    elif args.command == "stop":
        cmd_stop(args)
    elif args.command == "resume":
        cmd_resume(args)
    elif args.command == "debug":
        cmd_debug(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
