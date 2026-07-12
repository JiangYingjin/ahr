"""ahr stop — 停止正在运行的运行。"""

import json
import os
import signal
from pathlib import Path


RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))
"""运行日志目录，可通过 AHR_LOG_DIR 环境变量覆盖。"""


def cmd_stop(args):
    """停止指定运行（发送 SIGTERM 信号）。"""
    run_dir = RUNS_DIR / args.run_id
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return

    meta = _read_meta(run_dir)
    pid = meta.get("pid")
    if not pid:
        print(f"  (no PID recorded)")
        return

    try:
        os.kill(pid, signal.SIGTERM)
        _write_status_file(run_dir, "stopped")
        print(f"  ✅ stopped PID {pid}")
    except ProcessLookupError:
        _write_status_file(run_dir, "stopped (process gone)")
        print(f"  (PID {pid} not running — status updated)")
    except PermissionError:
        print(f"  Error: permission denied to kill PID {pid}")


def _read_meta(d: Path) -> dict:
    """读取运行目录的 meta.json 文件。"""
    p = d / "meta.json"
    if not p.exists(): return {}
    try: return json.loads(p.read_text())
    except Exception: return {}


def _write_status_file(run_dir: Path, status: str):
    """将状态写入运行目录的 status 文件。"""
    s = run_dir / "status"
    s.parent.mkdir(parents=True, exist_ok=True)
    s.write_text(status)
