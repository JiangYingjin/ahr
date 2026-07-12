"""ahr reject — 拒绝运行中待处理的工具调用。"""

import json
import os
from pathlib import Path


RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))
"""运行日志目录，可通过 AHR_LOG_DIR 环境变量覆盖。"""


def cmd_reject(args):
    """拒绝指定运行中待处理的工具调用。"""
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
        # 写入决策文件标记为拒绝
        (f.parent / f"{f.stem}.decision").write_text(
            json.dumps({"decision": "reject", "feedback": args.feedback or "rejected (cli)"},
                       ensure_ascii=False))
        f.unlink()  # 删除待处理请求文件
        n += 1

    print(f"  ✅ {n} pending tool(s) rejected")


def _parse_ids(s: str) -> set[int]:
    """解析逗号分隔的索引字符串为整数集合。"""
    return {int(p.strip()) for p in s.split(",") if p.strip().isdigit()}
