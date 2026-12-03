"""ahr export — 把 run 事件导出到外部观测平台（默认 dry-run）。"""
from __future__ import annotations

import json
import os
from argparse import Namespace
from pathlib import Path

from runtime.events.store import resolve_run_dir
from runtime.export.langfuse import export_run


def _events_path(run: str) -> Path:
    direct = Path(run)
    if direct.is_file():
        return direct
    run_dir = resolve_run_dir(run)
    if run_dir is None:
        raise FileNotFoundError(f"run not found: {run}")
    path = run_dir / "events.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"events.jsonl not found in {run_dir}")
    return path


def cmd_export(args: Namespace) -> None:
    sub = getattr(args, "export_command", None)
    if sub != "langfuse":
        print("用法: ahr export langfuse <run> [--send]")
        return

    path = _events_path(args.run)
    result = export_run(
        path,
        dry_run=not args.send,
        host=os.environ.get("LANGFUSE_HOST", ""),
        public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
        secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.send:
        print("\n(dry-run：未发送；设置 LANGFUSE_HOST/PUBLIC_KEY/SECRET_KEY 后加 --send)")