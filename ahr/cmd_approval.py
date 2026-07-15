"""ahr approve / ahr reject — 批准或拒绝待处理的工具调用。"""

import json
import os
from pathlib import Path

RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def _parse_ids(s: str) -> set[int]:
    return {int(p.strip()) for p in s.split(",") if p.strip().isdigit()}


def _list_pending(run_dir: Path):
    pending_dir = run_dir / "pending"
    if not pending_dir.exists():
        return []
    return sorted(pending_dir.glob("*.json"))


def _resolve_run(run_id: str) -> Path | None:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists():
        print(f"  Error: run '{run_id}' not found")
        return None
    return run_dir


def _act(run_id: str, action: str, feedback: str, ids: str | None):
    run_dir = _resolve_run(run_id)
    if not run_dir:
        return
    pending = _list_pending(run_dir)
    if not pending:
        print("  (no pending approvals)")
        return
    target = _parse_ids(ids) if ids else set()
    n = 0
    for idx, f in enumerate(pending, 1):
        if target and idx not in target:
            continue
        (f.parent / f"{f.stem}.decision").write_text(
            json.dumps({"decision": action, "feedback": feedback or f"{action} (cli)"},
                       ensure_ascii=False))
        f.unlink()
        n += 1
    print(f"  ✅ {n} pending tool(s) {action}")


def cmd_approve(args):
    _act(args.run_id, "once" if not getattr(args, "decision", None) else args.decision,
         args.feedback or "approved (cli)", args.id)


def cmd_reject(args):
    _act(args.run_id, "reject", args.feedback or "rejected (cli)", args.id)
