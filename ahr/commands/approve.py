"""ahr approve — approve/reject pending tool calls in a run."""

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

    if args.all:
        for f in pending:
            decision = {"decision": "once" if not args.reject else "reject",
                        "feedback": args.feedback or "approved (batch)"}
            (f.parent / f.name.replace(".json", ".decision")).write_text(
                json.dumps(decision, ensure_ascii=False))
            f.unlink()
        print(f"  ✅ {len(pending)} pending tools {'approved' if not args.reject else 'rejected'}")
        return

    # Show pending
    print(f"  Pending approvals for {args.run_id}:")
    for f in pending:
        req = json.loads(f.read_text())
        tool = req.get("tool", "?")
        reason = req.get("reason", "")
        args_preview = str(req.get("args", {}))[:80]
        call_id = f.stem
        print(f"    [{call_id[:8]}] {tool}({args_preview})  {reason}")

    if args.approve_id:
        f = pending_dir / f"{args.approve_id}.json"
        if f.exists():
            decision = {"decision": "once", "feedback": args.feedback or ""}
            (f.parent / f"{args.approve_id}.decision").write_text(
                json.dumps(decision, ensure_ascii=False))
            f.unlink()
            print(f"  ✅ approved {args.approve_id}")
