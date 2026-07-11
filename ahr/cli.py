"""CLI entry point for ahr."""

import argparse
import sys

from ahr.commands.run import cmd_run
from ahr.commands.tui import cmd_tui


def main():
    parser = argparse.ArgumentParser(description="Agent Harness Runtime")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="One-shot task execution")
    run_p.add_argument("task", help="Task description")
    run_p.add_argument("--record", help="Path to record JSONL events")
    run_p.add_argument("--replay", help="Path to replay JSONL events (mock LLM)")

    sub.add_parser("tui", help="Interactive TUI (experimental, feature-frozen)")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "tui":
        cmd_tui()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
