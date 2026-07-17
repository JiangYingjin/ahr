"""事件存储工具：目录/文件/聚合，零 CLI 依赖。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from runtime.settings import settings


def run_dir(run_id: str) -> Path:
    """将 run_id 解析为目录 Path。"""
    return settings.log_dir / run_id


def make_run_id() -> str:
    """可读、可排序、sub-second 唯一的运行 ID。

    格式 ``run-20260717-190321-123456``，用 ``-`` 代替 ``_`` 便于 shell 双击选中。
    外部调用方可传入任意字符串（如 UUID）到各 run() 的 ``run_id`` 参数。
    """
    return "run-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def new_run_dir(run_id: str | None = None) -> Path:
    rid: str = run_id or make_run_id()
    if len(rid.encode("utf-8")) > 200:
        raise ValueError(
            f"run_id too long ({len(rid)} chars / {len(rid.encode('utf-8'))} bytes) — "
            f"max 200 bytes to leave room for events.jsonl etc."
        )
    path: Path = settings.log_dir / rid
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_events(run_dir: Path) -> Path:
    return run_dir / "events.jsonl" if run_dir.is_dir() else run_dir


def resolve_run_dir(path_or_id: str) -> Path | None:
    p = Path(path_or_id)
    if not p.exists():
        p = settings.log_dir / path_or_id
    return p if p.exists() else None


def write_live_meta(run_dir: Path, meta: dict) -> None:
    """幂等写入正在运行的 meta.json。

    保留已有的 run_id/created_at/model 等字段，
    覆盖/增补运行中的计数指标。
    运行结束时由 ``write_status(…, "done", …)`` 覆盖为终态。
    """
    p: Path = run_dir / "meta.json"
    current: dict = json.loads(p.read_text()) if p.exists() else {}
    current["status"] = "running"
    current.update(meta)
    p.write_text(json.dumps(current, ensure_ascii=False))


def write_meta(run_dir: Path, info: dict) -> None:
    (run_dir / "meta.json").write_text(
        json.dumps({**info, "event_version": 1,
                    "created_at": datetime.now().astimezone().isoformat()},
                   ensure_ascii=False))


def read_meta(run_dir: Path) -> dict:
    p = run_dir / "meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def write_status(run_dir: Path, status: str, meta: dict) -> None:
    parts: list[str] = [status]
    for k in ("steps", "turns", "tool_calls", "prompt_tokens", "completion_tokens",
              "cache_read_tokens", "input_tokens", "cache_rate", "cost",
              "total_duration_ms", "pending"):
        v = meta.get(k)
        if v is not None:
            parts.append(f"{k}={v}")
    (run_dir / "status").write_text("  ".join(parts))
    meta_path: Path = run_dir / "meta.json"
    if meta_path.exists():
        current: dict = json.loads(meta_path.read_text())
        current.update(meta)
        current["status"] = status
        meta_path.write_text(json.dumps(current, ensure_ascii=False))


def aggregate_usage(events_path: Path) -> dict:
    if not events_path.exists():
        return {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0, "steps": 0, "turns": 0,
                "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "cost": 0}
    prompt = completion = cache_read = input_t = tool_calls = steps = turns = 0
    cost: float = 0.0
    first_ts = last_ts = None
    for line in open(events_path):
        line = line.strip()
        if not line:
            continue
        try:
            e: dict = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts_str: str = e.get("ts", "")
        if ts_str:
            try:
                dt: datetime = datetime.fromisoformat(ts_str)
                if first_ts is None or dt < first_ts:
                    first_ts = dt
                if last_ts is None or dt > last_ts:
                    last_ts = dt
            except (ValueError, TypeError):
                pass
        if e.get("type") == "llm_response":
            steps += 1
            u: dict = e.get("usage", {}) or {}
            prompt += u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
            completion += u.get("completion_tokens", u.get("output_tokens", 0)) or 0
            cache_read += u.get("cache_read_tokens", 0) or 0
            input_t += u.get("input_tokens", 0) or 0
            cd: dict = e.get("cost_details", e.get("usage", {}).get("cost_details", {})) or {}
            cost += cd.get("upstream_inference_cost", 0) or 0
        elif e.get("type") == "tool_result":
            tool_calls += 1
        elif e.get("type") == "turn_done":
            turns += 1
    total_duration_ms: float = round((last_ts - first_ts).total_seconds() * 1000, 1) if first_ts and last_ts else 0.0
    return {
        "steps": steps, "turns": turns, "prompt_tokens": prompt, "completion_tokens": completion,
        "tool_calls": tool_calls, "cache_read_tokens": cache_read, "input_tokens": input_t,
        "cache_rate": round(cache_read / prompt, 4) if prompt else 0,
        "cost": cost, "total_duration_ms": total_duration_ms,
    }


def read_status(run_dir: Path) -> tuple[str, int, int, int]:
    """解析运行状态文件。返回 (status, tokens_sum, tool_calls, pending)。"""
    p = run_dir / "status"
    if not p.exists():
        return "?", 0, 0, 0
    try:
        parts = p.read_text().strip().split()
        status = parts[0] if parts else "?"
        tokens = _extract_int(parts, "prompt_tokens", 0) + _extract_int(parts, "completion_tokens", 0) or 0
        tools = _extract_int(parts, "tool_calls", 0)
        pending = _extract_int(parts, "pending", 0)
        return status, tokens, tools, pending
    except (OSError, ValueError):
        return "?", 0, 0, 0


def _extract_int(parts: list[str], key: str, default: int = 0) -> int:
    for p in parts:
        if p.startswith(key + "="):
            try:
                return int(p.split("=", 1)[1])
            except (ValueError, IndexError):
                return default
    return default


def count_events(run_dir: Path) -> int:
    """统计 events.jsonl 中的事件行数。"""
    p = run_dir / "events.jsonl"
    if not p.exists():
        return 0
    try:
        return sum(1 for line in open(p) if line.strip())
    except OSError:
        return 0


def count_threads(run_dir: Path) -> str:
    """扫描 events.jsonl 中的 thread_id 去重列表。"""
    p = run_dir / "events.jsonl"
    if not p.exists():
        return ""
    try:
        threads = set()
        with open(p) as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    threads.add(e.get("thread_id", "main"))
        return " + ".join(sorted(threads)[:5])
    except (json.JSONDecodeError, OSError):
        return "?"


@dataclass
class RunResult:
    """运行结果 — 跨 CLI/API 层复用。"""
    run_dir: Path
    steps: int = 0
    tool_calls: int = 0
    status: str = ""
    meta: dict = field(default_factory=dict)
    output: str = ""

    @property
    def run_id(self) -> str:
        return self.run_dir.name
