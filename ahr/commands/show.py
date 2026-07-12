"""ahr show — 单个运行的详细信息。"""

import json
import os
from pathlib import Path


RUNS_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))
"""运行日志目录，可通过 AHR_LOG_DIR 环境变量覆盖。"""


def cmd_show(args):
    """显示指定运行的详细信息。"""
    run_dir = RUNS_DIR / args.run_id
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return

    meta = _read_meta(run_dir)
    status, step, tokens, tools, pending = _read_status(run_dir)
    model = meta.get("model", "?")
    created = meta.get("created_at", "?")[:19]

    print(f"  Run:       {args.run_id}")
    print(f"  Status:    {status}", end="")
    if pending:
        print(f"  ({pending} pending)")
    else:
        print()
    print(f"  Model:     {model}")
    print(f"  Created:   {created}")
    # 事件和 token 摘要
    events_path = _find_events(run_dir)
    event_count = sum(1 for _ in open(events_path) if _.strip()) if events_path and events_path.exists() else 0
    print(f"  Events:    {event_count}  |  Tokens: {tokens:,}  |  Tools: {tools}")

    # 线程信息
    threads = _count_threads(events_path) if events_path and events_path.exists() else ""
    if threads:
        print(f"  Threads:   {threads}")

    # 待批准的工具调用
    pending_dir = run_dir / "pending"
    if pending_dir.exists():
        pendings = sorted(pending_dir.glob("*.json"))
        if pendings:
            print(f"\n  Pending ({len(pendings)}):")
            for idx, f in enumerate(pendings, 1):
                req = json.loads(f.read_text())
                tool = req.get("tool", "?")
                reason = req.get("reason", "")
                args_s = str(req.get("args", {}))[:80]
                print(f"    [{idx}]  🔧  {tool}({args_s})  {reason}")

    # 最近事件预览
    if events_path and events_path.exists():
        print(f"\n  Recent events:")
        with open(events_path) as f:
            lines = f.readlines()
        for line in lines[-10:]:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
                tid = e.get("thread_id", "?")[:8]
                t = e["type"]
                seq = e["seq"]
                if t == "llm_response":
                    tc = len(e.get("tool_calls", []))
                    print(f"    {tid}  seq={seq}  llm  tc={tc}")
                elif t == "tool_result":
                    print(f"    {tid}  seq={seq}  {e.get('tool','?')}")
                elif t in ("session_init", "user_message", "agent_done"):
                    print(f"    {tid}  seq={seq}  {t}")
                else:
                    print(f"    {tid}  seq={seq}  {t}")
            except (json.JSONDecodeError, KeyError):
                pass


def _read_meta(d: Path) -> dict:
    """读取运行目录的 meta.json 文件。"""
    p = d / "meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _read_status(d: Path) -> tuple:
    """读取状态文件，返回 (status, step, tokens, tool_calls, pending)。"""
    p = d / "status"
    if not p.exists():
        return "?", 0, 0, 0, 0
    try:
        text = p.read_text().strip()
        parts = text.split()
        status = parts[0] if parts else "?"
        step = _extract(parts, "step", int)
        tokens = _extract(parts, "tokens", int)
        tools = _extract(parts, "tool_calls", int)
        pending = _extract(parts, "pending", int)
        return status, step, tokens, tools, pending
    except (OSError, ValueError):
        return "?", 0, 0, 0, 0


def _find_events(d: Path) -> Path:
    """获取事件文件路径。"""
    p = d / "events.jsonl"
    return p if p.exists() else d


def _count_threads(events_path: Path) -> str:
    """统计事件文件中的线程 ID 并返回去重后的线程列表。"""
    try:
        threads = set()
        with open(events_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    e = json.loads(line)
                    threads.add(e.get("thread_id", "main"))
        return " + ".join(sorted(threads)[:5])
    except (json.JSONDecodeError, OSError):
        return "?"


def _extract(parts: list, key: str, typ=type):
    """从状态文本的键值对片段中提取指定字段的值。"""
    for p in parts:
        if p.startswith(key + "="):
            return typ(p.split("=", 1)[1])
    return 0
