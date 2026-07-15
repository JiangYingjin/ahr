"""ahr stop — 停止正在运行的运行。"""

import json
import os
import signal
from pathlib import Path

RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


def cmd_stop(args):
    run_dir = RUNS_DIR / args.run_id
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return
    meta = _read_meta(run_dir)
    pid = meta.get("pid")
    if not pid:
        print("  (no PID recorded)")
        return
    try:
        os.kill(pid, signal.SIGTERM)
        _write_status(run_dir, "stopped")
        print(f"  ✅ stopped PID {pid}")
    except ProcessLookupError:
        _write_status(run_dir, "stopped (process gone)")
        print(f"  (PID {pid} not running — status updated)")
    except PermissionError:
        print(f"  Error: permission denied to kill PID {pid}")


def _read_meta(d: Path) -> dict:
    p = d / "meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _write_status(run_dir: Path, status: str):
    (run_dir / "status").write_text(status)
