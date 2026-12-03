"""从会话事件中启发式提取记忆（默认只提取用户显式表述）。

不调 LLM：只认「记住 / 以后 / 偏好 / 不要 / 一律」这类明确信号。
LLM 提炼留给后续版本，避免默认引入额外成本与噪声。
"""
from __future__ import annotations

import hashlib

from runtime.events.recorder import load_events
from runtime.memory.store import MemoryEntry, add_entry

_EXPLICIT_MARKERS = ("记住", "以后", "往后", "今后", "偏好", "不要", "一律", "必须", "always", "never")


def _short(text: str, limit: int = 60) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[:limit] + "…"


def _name_for(text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"pref-{digest}"


def extract_from_events(events: list[dict], run_id: str = "") -> list[MemoryEntry]:
    """从 main 线程的 user_message 里提取显式偏好。"""
    entries: list[MemoryEntry] = []
    seen: set[str] = set()
    for event in events:
        if event.get("type") != "user_message":
            continue
        if event.get("thread_id", "main") != "main":
            continue
        content = str(event.get("content", "")).strip()
        if not content or len(content) < 4:
            continue
        lowered = content.lower()
        if not any(marker in lowered for marker in _EXPLICIT_MARKERS):
            continue
        if content in seen:
            continue
        seen.add(content)
        entries.append(MemoryEntry(
            name=_name_for(content),
            description=_short(content),
            body=content,
            source_run=run_id,
            confidence="high",
        ))
    return entries


def extract_from_run(events_path: str, domain: str = "general") -> list[MemoryEntry]:
    events = load_events(events_path)
    run_id = events_path.rstrip("/").split("/")[-2] if events_path.endswith("events.jsonl") else ""
    entries = extract_from_events(events, run_id=run_id)
    for entry in entries:
        entry.domain = domain
        add_entry(entry)
    return entries