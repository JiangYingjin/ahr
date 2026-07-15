"""ahr approve / ahr reject — 批准或拒绝待处理的工具调用。

两命令共享 RUNS_DIR 和 _parse_ids，合并至此文件。"""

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


def cmd_approve(args):
    run_dir = _resolve_run(args.run_id)
    if not run_dir:
        return
    pending = _list_pending(run_dir)
    if not pending:
        print(f"  (no pending approvals)")
        return
    target = _parse_ids(args.id) if args.id else set()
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


def cmd_reject(args):
    run_dir = _resolve_run(args.run_id)
    if not run_dir:
        return
    pending = _list_pending(run_dir)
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
