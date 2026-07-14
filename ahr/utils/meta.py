"""Run metadata helpers: directory management, meta.json I/O, usage aggregation."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional


LOG_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))
"""运行日志目录，可通过 AHR_LOG_DIR 环境变量覆盖。"""


def new_run_dir() -> Path:
    """Create a new run directory with a timestamp-based name."""
    run_id = "run_" + __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]
    path = LOG_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_events(run_dir: Path) -> Path:
    """Resolve events.jsonl path — either in a run directory or a direct file path."""
    return run_dir / "events.jsonl" if run_dir.is_dir() else run_dir


def count_lines(path: Path) -> int:
    """Count non-empty lines in a file (0 if file doesn't exist)."""
    if not path.exists():
        return 0
    try:
        return sum(1 for line in open(path) if line.strip())
    except OSError:
        return 0


def write_meta(run_dir: Path, info: dict):
    """Write meta.json with event_version and timestamp."""
    (run_dir / "meta.json").write_text(
        json.dumps({**info, "event_version": 1,
                    "created_at": __import__("datetime").datetime.now().astimezone().isoformat()},
                   ensure_ascii=False)
    )


def write_status(run_dir: Path, status: str, meta: dict):
    """Write a human-readable status line and merge meta into meta.json."""
    parts = [status]
    for k in ("events", "tool_calls", "prompt_tokens", "completion_tokens",
              "cache_read_tokens", "input_tokens", "cache_rate", "cost",
              "total_duration_ms", "pending"):
        v = meta.get(k)
        if v is not None:
            parts.append(f"{k}={v}")
    (run_dir / "status").write_text("  ".join(parts))
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        current = json.loads(meta_path.read_text())
        current.update(meta)
        current["status"] = status
        current.pop("step", None)
        meta_path.write_text(json.dumps(current, ensure_ascii=False))


def aggregate_usage(events_path: Path) -> dict:
    """Aggregate token usage, tool_calls, cache_rate, cost, and total duration.

    Reads events.jsonl and sums usage across all threads.
    total_duration_ms is computed from the first → last event timestamp.
    """
    from datetime import datetime

    if not events_path.exists():
        return {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0,
                "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "cost": 0}

    prompt = 0
    completion = 0
    cache_read = 0
    input_t = 0
    tool_calls = 0
    events = 0
    cost = 0.0
    first_ts: datetime | None = None
    last_ts: datetime | None = None

    for line in open(events_path):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue

        ts_str = e.get("ts", "")
        if ts_str:
            try:
                dt = datetime.fromisoformat(ts_str)
                if first_ts is None or dt < first_ts:
                    first_ts = dt
                if last_ts is None or dt > last_ts:
                    last_ts = dt
            except (ValueError, TypeError):
                pass

        if e.get("type") == "llm_response":
            events += 1
            u = e.get("usage", {}) or {}
            prompt += u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
            completion += u.get("completion_tokens", u.get("output_tokens", 0)) or 0
            crt = u.get("cache_read_tokens", 0) or 0
            cache_read += crt
            it = u.get("input_tokens", 0) or 0
            input_t += it
            cd = u.get("cost_details") or {}
            cost += cd.get("upstream_inference_cost", 0) or 0

        elif e.get("type") == "tool_result":
            events += 1
            tool_calls += 1

    global_rate = round(cache_read / prompt, 4) if prompt > 0 else 0
    total_duration_ms = round((last_ts - first_ts).total_seconds() * 1000, 1) if first_ts and last_ts else 0.0

    return {
        "events": events,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "tool_calls": tool_calls,
        "cache_read_tokens": cache_read,
        "input_tokens": input_t,
        "cache_rate": global_rate,
        "cost": round(cost, 6),
        "total_duration_ms": total_duration_ms,
    }


__all__ = [
    "LOG_DIR", "new_run_dir", "find_events", "count_lines",
    "write_meta", "write_status", "aggregate_usage",
]
