"""Tool output storage — 超限输出写入磁盘，返回头尾预览 + 路径引用。"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024
RETENTION_DAYS = 7


def _path() -> Path:
    base = Path(os.environ.get("AHR_LOG_DIR", Path.home() / "log" / "ahr"))
    return base / "tool-output" / "managed"


def truncate(content: str, tool: str = "", tool_call_id: str = "",
             max_lines: int = DEFAULT_MAX_LINES,
             max_bytes: int = DEFAULT_MAX_BYTES) -> str:
    lines = content.split("\n")
    if len(lines) <= max_lines and len(content.encode("utf-8")) <= max_bytes:
        return content

    store = _path()
    store.mkdir(parents=True, exist_ok=True)
    # cleanup expired
    now = time.time()
    for f in store.iterdir():
        if f.suffix == ".txt" and now - f.stat().st_mtime > RETENTION_DAYS * 86400:
            f.unlink()

    fp = store / f"{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:12]}.txt"
    fp.write_text(content, encoding="utf-8")

    hl = max(1, max_lines // 2)
    head = "\n".join(lines[:hl])
    tail = "\n".join(lines[-hl:]) if hl * 2 < len(lines) else ""
    marker = f"\n\n... output truncated ({len(lines)} lines, {len(content.encode('utf-8'))} bytes); full content at {fp.resolve()} ...\n\n"
    return f"{head}{marker}{tail}" if tail else f"{head}{marker}"
