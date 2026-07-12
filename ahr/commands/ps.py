"""ahr ps — 列出活跃和已完成的运行，显示实时状态。"""

import json
import os
from pathlib import Path


RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))
"""运行日志目录，可通过 AHR_LOG_DIR 环境变量覆盖。"""


def cmd_ps(args):
    """打印所有运行目录及其状态信息。"""
    if not RUNS_DIR.exists():
        print("  (no runs)")
        return

    dirs = sorted(RUNS_DIR.iterdir(), reverse=True)
    if not dirs:
        print("  (no runs)")
        return

    pid_file = Path("/proc/self")
    print(f"  {'PID':>7}  {'RUN':32s}  {'STATUS':20s}  {'EVENTS':>6}  {'TOKENS':>9}  {'TOOLS':>4}")
    print(f"  {'─'*7}  {'─'*32}  {'─'*20}  {'─'*6}  {'─'*9}  {'─'*4}")

    for d in dirs[:20]:
        if not d.is_dir():
            continue
        meta = _read_meta(d)
        status, step, tokens, tools = _read_status(d)
        pid = meta.get("pid", "?")
        events_count = _count_events(d)
        print(f"  {str(pid):>7}  {d.name:32s}  {status:20s}  {events_count:>6}  {tokens:>9,}  {tools:>4}")

    if len(dirs) > 20:
        print(f"  ... ({len(dirs) - 20} more)")


def _count_events(d: Path) -> int:
    """统计 events.jsonl 中的事件行数。"""
    p = d / "events.jsonl"
    if not p.exists():
        return 0
    try:
        n = 0
        with open(p) as f:
            for line in f:
                if line.strip():
                    n += 1
        return n
    except OSError:
        return 0

    # 注意：下方代码为死代码（重复检查），保留以维护兼容
    if len(dirs) > 20:
        print(f"  ... ({len(dirs) - 20} more)")


def _read_meta(d: Path) -> dict:
    """读取运行目录的 meta.json 文件。"""
    meta_path = d / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _read_status(d: Path) -> tuple[str, int, int, int]:
    """读取状态文件，返回 (status, events, tokens, tool_calls)。"""
    status_path = d / "status"
    if not status_path.exists():
        return "?", 0, 0, 0
    try:
        text = status_path.read_text().strip()
        parts = text.split()
        status = parts[0] if parts else "?"
        events = _extract(parts, "events", int)
        inp = _extract(parts, "prompt_tokens", int)
        out = _extract(parts, "completion_tokens", int)
        tools = _extract(parts, "tool_calls", int)
        return status, events, inp + out, tools
    except (OSError, ValueError):
        return "?", 0, 0, 0


def _extract(parts: list, key: str, typ=type):
    """从状态文本的键值对片段中提取指定字段的值。"""
    for p in parts:
        if p.startswith(key + "="):
            return typ(p.split("=", 1)[1])
    return 0
