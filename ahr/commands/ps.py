"""ahr ps — list active and completed runs with live status."""

import json
import os
from pathlib import Path


RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def cmd_ps(args):
    """Print all run directories with status."""
    if not RUNS_DIR.exists():
        print("  (no runs)")
        return

    dirs = sorted(RUNS_DIR.iterdir(), reverse=True)
    if not dirs:
        print("  (no runs)")
        return

    pid_file = Path("/proc/self")
    print(f"  {'PID':>7}  {'RUN':32s}  {'STATUS':20s}  {'EVENTS':>6}  {'TOKENS':>9}  {'TOOLS':>4}")
    print(f"  {'─'*7}  {'─'*32}  {'─'*20}  {'─'*6}  {'─'*9}  {'─'*4}")

    for d in dirs[:20]:
        if not d.is_dir():
            continue
        meta = _read_meta(d)
        status, step, tokens, tools = _read_status(d)
        pid = meta.get("pid", "?")
        events_count = _count_events(d)
        print(f"  {str(pid):>7}  {d.name:32s}  {status:20s}  {events_count:>6}  {tokens:>9,}  {tools:>4}")

    if len(dirs) > 20:
        print(f"  ... ({len(dirs) - 20} more)")


def _count_events(d: Path) -> int:
    p = d / "events.jsonl"
    if not p.exists():
        return 0
    try:
        n = 0
        with open(p) as f:
            for line in f:
                if line.strip():
                    n += 1
        return n
    except OSError:
        return 0

    if len(dirs) > 20:
        print(f"  ... ({len(dirs) - 20} more)")


def _read_meta(d: Path) -> dict:
    meta_path = d / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _read_status(d: Path) -> tuple[str, int, int, int]:
    status_path = d / "status"
    if not status_path.exists():
        return "?", 0, 0, 0
    try:
        text = status_path.read_text().strip()
        parts = text.split()
        status = parts[0] if parts else "?"
        events = _extract(parts, "events", int)
        inp = _extract(parts, "prompt_tokens", int)
        out = _extract(parts, "completion_tokens", int)
        tools = _extract(parts, "tool_calls", int)
        return status, events, inp + out, tools
    except (OSError, ValueError):
        return "?", 0, 0, 0


def _extract(parts: list, key: str, typ=type):
    for p in parts:
        if p.startswith(key + "="):
            return typ(p.split("=", 1)[1])
    return 0
