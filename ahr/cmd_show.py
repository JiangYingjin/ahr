"""ahr show — 单个运行的详细信息。"""

import json
import os
from pathlib import Path

RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def cmd_show(args):
    run_dir = RUNS_DIR / args.run_id
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return
    meta = _read_meta(run_dir)
    status, tokens, tools, pending = _read_status(run_dir)
    print(f"  Run:       {args.run_id}")
    print(f"  Status:    {status}", end="")
    print(f"  ({pending} pending)" if pending else "")
    print(f"  Model:     {meta.get('model', '?')}")
    print(f"  Created:   {(meta.get('created_at', '?') or '?')[:19]}")
    events_path = run_dir / "events.jsonl"
    event_count = sum(1 for _ in open(events_path) if _.strip()) if events_path.exists() else 0
    print(f"  Events:    {event_count}  |  Tokens: {tokens:,}  |  Tools: {tools}")
    threads = _count_threads(events_path) if events_path.exists() else ""
    if threads:
        print(f"  Threads:   {threads}")

    pending_dir = run_dir / "pending"
    if pending_dir.exists():
        ps = sorted(pending_dir.glob("*.json"))
        if ps:
            print(f"\n  Pending ({len(ps)}):")
            for idx, f in enumerate(ps, 1):
                req = json.loads(f.read_text())
                print(f"    [{idx}]  🔧  {req.get('tool', '?')}({str(req.get('args', {}))[:80]})  {req.get('reason', '')}")

    if events_path.exists():
        print("\n  Recent events:")
        with open(events_path) as f:
            for line in f.readlines()[-10:]:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                    tid, t, seq = e.get("thread_id", "?")[:8], e["type"], e["seq"]
                    if t == "llm_response":
                        print(f"    {tid}  seq={seq}  llm  tc={len(e.get('tool_calls', []))}")
                    elif t == "tool_result":
                        print(f"    {tid}  seq={seq}  {e.get('tool','?')}")
                    else:
                        print(f"    {tid}  seq={seq}  {t}")
                except (json.JSONDecodeError, KeyError):
                    pass


def _read_meta(d: Path) -> dict:
    p = d / "meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _read_status(d: Path):
    p = d / "status"
    if not p.exists():
        return "?", 0, 0, 0
    try:
        parts = p.read_text().strip().split()
        status = parts[0] if parts else "?"
        tokens = _extract(parts, "tokens", int)
        tools = _extract(parts, "tool_calls", int)
        pending = _extract(parts, "pending", int)
        return status, tokens, tools, pending
    except (OSError, ValueError):
        return "?", 0, 0, 0


def _count_threads(p: Path) -> str:
    try:
        threads = set()
        with open(p) as f:
            for line in f:
                if line.strip():
                    threads.add(json.loads(line).get("thread_id", "main"))
        return " + ".join(sorted(threads)[:5])
    except (json.JSONDecodeError, OSError):
        return "?"


def _extract(parts: list, key: str, typ=type):
    for p in parts:
        if p.startswith(key + "="):
            return typ(p.split("=", 1)[1])
    return 0
