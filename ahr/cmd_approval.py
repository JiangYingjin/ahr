"""ahr approve / ahr reject — 批准或拒绝待处理的工具调用。"""

import json
from pathlib import Path

from runtime.events.store import run_dir as _run_dir


def _parse_ids(s: str) -> set[int]:
    return {int(p.strip()) for p in s.split(",") if p.strip().isdigit()}


def _list_pending(run_dir: Path):
    pending_dir = run_dir / "pending"
    if not pending_dir.exists():
        return []
    return sorted(pending_dir.glob("*.json"))


def _act(run_id: str, action: str, feedback: str, ids: str | None):
    rd = _run_dir(run_id)
    if not rd.exists():
        print(f"  Error: run '{run_id}' not found")
        return
    pending = _list_pending(rd)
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
