"""ahr approve — approve pending tool calls in a run."""

import json
import os
from pathlib import Path


RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def cmd_approve(args):
    run_dir = RUNS_DIR / args.run_id
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return

    pending_dir = run_dir / "pending"
    if not pending_dir.exists():
        print(f"  (no pending approvals)")
        return

    pending = sorted(pending_dir.glob("*.json"))
    if not pending:
        print(f"  (no pending approvals)")
        return

    target = _parse_ids(args.id) if args.id else set()

    # List mode
    if not args.id:
        print(f"  Run {args.run_id} ({len(pending)} pending):\n")
        for idx, f in enumerate(pending, 1):
            req = json.loads(f.read_text())
            tool = req.get("tool", "?")
            reason = req.get("reason", "")
            args_s = str(req.get("args", {}))[:80]
            print(f"    [{idx}]  🔧  {tool}({args_s})  {reason}")
        print(f"  → ahr approve {args.run_id}              (approve all)")
        print(f"  → ahr approve {args.run_id} --id 2,3      (approve specific)")
        print(f"  → ahr reject  {args.run_id}              (reject all)")
        return

    n = 0
    for idx, f in enumerate(pending, 1):
        if target and idx not in target:
            continue
        (f.parent / f"{f.stem}.decision").write_text(
            json.dumps({"decision": "once", "feedback": args.feedback or "approved (cli)"},
                       ensure_ascii=False))
        f.unlink()
        n += 1

    print(f"  ✅ {n} pending tool(s) approved")


def _parse_ids(s: str) -> set[int]:
    return {int(p.strip()) for p in s.split(",") if p.strip().isdigit()}
