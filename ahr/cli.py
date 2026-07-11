"""CLI entry point for ahr."""

import argparse
import sys

from ahr.commands.run import cmd_run
from ahr.commands.tui import cmd_tui
from ahr.commands.debug import cmd_debug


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

    sub.add_parser("tui", help="Interactive TUI (experimental, feature-frozen)")

    debug_p = sub.add_parser("debug", help="Inspect runtime internals")
    debug_p.add_argument("sub", choices=["tools", "mcp", "model", "runtime"],
                         help="What to inspect")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "tui":
        cmd_tui()
    elif args.command == "debug":
        cmd_debug(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
