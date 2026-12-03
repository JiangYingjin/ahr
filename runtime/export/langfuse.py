"""可选导出通道：把 events.jsonl 转成 Langfuse ingestion 批次。

- 默认 dry-run：只构造批次并返回统计，不发网络请求。
- AHR 的 JSONL 始终是事实来源；exporter 失败不影响主流程。
- 不依赖 Langfuse SDK，直接用 httpx 调公开 ingestion API。
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from runtime.events.recorder import load_events


def _uid() -> str:
    return uuid.uuid4().hex


def build_batch(events: list[dict[str, Any]], run_id: str = "") -> list[dict[str, Any]]:
    """构造 Langfuse ingestion batch（trace + generation + span）。"""
    main = [e for e in events if e.get("thread_id", "main") == "main"]
    if not main:
        return []

    trace_id = run_id or _uid()
    users = [e.get("content", "") for e in main if e.get("type") == "user_message"]
    turns = [e for e in main if e.get("type") == "turn_done"]
    output = ""
    if turns:
        output = str(turns[-1].get("last_output", ""))
    if not output:
        llm_with_content = [e for e in main if e.get("type") == "llm_response" and e.get("content")]
        if llm_with_content:
            output = str(llm_with_content[-1].get("content", ""))

    batch: list[dict[str, Any]] = [{
        "type": "trace-create",
        "id": _uid(),
        "timestamp": main[0].get("ts", ""),
        "body": {
            "id": trace_id,
            "name": run_id or "ahr-run",
            "input": users[-1] if users else "",
            "output": output,
            "timestamp": main[0].get("ts", ""),
        },
    }]

    for event in main:
        etype = event.get("type", "")
        if etype == "llm_response":
            usage = event.get("usage", {})
            batch.append({
                "type": "generation-create",
                "id": _uid(),
                "timestamp": event.get("ts", ""),
                "body": {
                    "id": _uid(),
                    "traceId": trace_id,
                    "name": "llm",
                    "model": event.get("model", ""),
                    "startTime": event.get("ts", ""),
                    "endTime": event.get("ts", ""),
                    "output": event.get("content", ""),
                    "usage": {
                        "input": int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
                        "output": int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
                        "total": int(usage.get("total_tokens", 0) or 0),
                    },
                },
            })
        elif etype == "tool_result":
            batch.append({
                "type": "span-create",
                "id": _uid(),
                "timestamp": event.get("ts", ""),
                "body": {
                    "id": _uid(),
                    "traceId": trace_id,
                    "name": f"tool:{event.get('tool', '')}",
                    "startTime": event.get("ts", ""),
                    "endTime": event.get("ts", ""),
                    "output": str(event.get("content", ""))[:2000],
                    "level": "DEFAULT" if event.get("success", True) else "ERROR",
                },
            })
    return batch


def export_run(
    events_path: str | Path,
    dry_run: bool = True,
    host: str = "",
    public_key: str = "",
    secret_key: str = "",
    timeout: float = 15.0,
) -> dict[str, Any]:
    """导出一次 run；dry_run=True 时只返回批次统计。"""
    path = Path(events_path)
    events = load_events(str(path))
    run_id = path.parent.name if path.name == "events.jsonl" else path.stem
    batch = build_batch(events, run_id=run_id)
    result: dict[str, Any] = {
        "run_id": run_id,
        "items": len(batch),
        "types": {
            t: sum(1 for b in batch if b["type"] == t)
            for t in {b["type"] for b in batch}
        },
        "sent": False,
    }
    if dry_run:
        result["sample"] = batch[:3]
        return result

    if not (host and public_key and secret_key):
        raise ValueError("send 模式需要 host/public_key/secret_key")

    import httpx
    response = httpx.post(
        f"{host.rstrip('/')}/api/public/ingestion",
        auth=(public_key, secret_key),
        json={"batch": batch},
        timeout=timeout,
    )
    response.raise_for_status()
    result["sent"] = True
    result["status"] = response.status_code
    return result