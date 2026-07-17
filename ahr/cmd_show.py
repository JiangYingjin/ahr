"""ahr show — 单个运行的详细信息。"""

import json

from runtime.events.store import read_meta, read_status, count_events, count_threads, run_dir as _run_dir


def cmd_show(args):
    rd = _run_dir(args.run_id)
    if not rd.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return
    meta = read_meta(rd)
    status, tokens, tools, pending = read_status(rd)
    print(f"  Run:       {args.run_id}")
    print(f"  Status:    {status}", end="")
    print(f"  ({pending} pending)" if pending else "")
    print(f"  Model:     {meta.get('model', '?')}")
    print(f"  Created:   {(meta.get('created_at', '?') or '?')[:19]}")
    events_path = rd / "events.jsonl"
    event_count = count_events(rd)
    print(f"  Events:    {event_count}  |  Tokens: {tokens:,}  |  Tools: {tools}")
    print(f"\n  Files:")
    print(f"    jsonl:    {events_path}")
    log_path = rd / "run.log"
    print(f"    log:      {log_path}")
    meta_path = rd / "meta.json"
    print(f"    meta:     {meta_path}")
    print(f"    status:   {rd / 'status'}")
    threads = count_threads(rd) if events_path.exists() else ""
    if threads:
        print(f"  Threads:   {threads}")

    pending_dir = rd / "pending"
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
