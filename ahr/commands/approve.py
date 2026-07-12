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

    # Parse --id into 1-based indices
    if args.id:
        target = set()
        for p in args.id.split(","):
            p = p.strip()
            if p.isdigit():
                target.add(int(p))
    else:
        target = set()

    # List pending if no --id and not --reject
    if not args.id and not args.reject:
        print(f"  Run {args.run_id} ({len(pending)} pending):\n")
        for idx, f in enumerate(pending, 1):
            req = json.loads(f.read_text())
            tool = req.get("tool", "?")
            reason = req.get("reason", "")
            args_s = str(req.get("args", {}))[:80]
            print(f"    [{idx}]  🔧  {tool}({args_s})  {reason}")
        print(f"  → ahr approve {args.run_id}              (approve all)")
        print(f"  → ahr approve {args.run_id} --id 2,3      (approve specific)")
        print(f"  → ahr approve {args.run_id} --reject      (reject all)")
        return

    # Process approvals
    n = 0
    for idx, f in enumerate(pending, 1):
        if target and idx not in target:
            continue
        decision = "reject" if args.reject else "once"
        feedback = args.feedback or ("rejected" if args.reject else "approved (cli)")
        (f.parent / f"{f.stem}.decision").write_text(
            json.dumps({"decision": decision, "feedback": feedback}, ensure_ascii=False))
        f.unlink()
        n += 1

    verdict = "rejected" if args.reject else "approved"
    print(f"  ✅ {n} pending tool(s) {verdict}")
