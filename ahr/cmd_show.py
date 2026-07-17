"""ahr show — 单个运行的详细信息。"""

import json

from runtime.settings import settings
from runtime.events.store import read_meta, read_status, count_events, count_threads, read_meta as _read_meta


def cmd_show(args):
    run_dir = settings.log_dir / args.run_id
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return
    meta = read_meta(run_dir)
    status, tokens, tools, pending = read_status(run_dir)
    print(f"  Run:       {args.run_id}")
    print(f"  Status:    {status}", end="")
    print(f"  ({pending} pending)" if pending else "")
    print(f"  Model:     {meta.get('model', '?')}")
    print(f"  Created:   {(meta.get('created_at', '?') or '?')[:19]}")
    events_path = run_dir / "events.jsonl"
    event_count = count_events(run_dir)
    print(f"  Events:    {event_count}  |  Tokens: {tokens:,}  |  Tools: {tools}")
    threads = count_threads(run_dir) if events_path.exists() else ""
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
