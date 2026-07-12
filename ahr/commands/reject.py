"""ahr reject — reject pending tool calls in a run."""

import json
import os
from pathlib import Path


RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def cmd_reject(args):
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

    n = 0
    for idx, f in enumerate(pending, 1):
        if target and idx not in target:
            continue
        (f.parent / f"{f.stem}.decision").write_text(
            json.dumps({"decision": "reject", "feedback": args.feedback or "rejected (cli)"},
                       ensure_ascii=False))
        f.unlink()
        n += 1

    print(f"  ✅ {n} pending tool(s) rejected")


def _parse_ids(s: str) -> set[int]:
    return {int(p.strip()) for p in s.split(",") if p.strip().isdigit()}
