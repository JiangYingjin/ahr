"""Tool output storage — 将超限输出写入磁盘，返回截断预览 + 路径引用。

设计参考 KiloCode ToolOutputStore：
- 行数 <= max_lines 且 字节 <= max_bytes → 原样返回
- 超出任一限制 → 写入磁盘，返回头尾预览 + 路径标记
- LLM 可通过 read_file 读取完整文件
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024  # 50 KB
STORAGE_DIR = "tool-output"
RETENTION_DAYS = 7


def _storage_root() -> Path:
    base = Path(os.environ.get("AHR_LOG_DIR", Path.home() / "log" / "ahr"))
    return base / STORAGE_DIR / "managed"


def truncate(content: str, tool: str, tool_call_id: str,
             max_lines: int = DEFAULT_MAX_LINES,
             max_bytes: int = DEFAULT_MAX_BYTES) -> str:
    """Truncate tool output if it exceeds limits, storing full content to disk.

    Returns either the original content (within limits) or a preview string with
    a path reference to the stored file.
    """
    lines = content.split("\n")
    size = len(content.encode("utf-8"))
    if len(lines) <= max_lines and size <= max_bytes:
        return content

    # Write full output to disk
    store = _storage_root()
    store.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:12]
    timestamp = time.strftime("%Y%m%d%H%M%S")
    file_id = f"{timestamp}_{uid}"
    content_path = store / f"{file_id}.txt"
    meta_path = store / f"{file_id}.json"

    content_path.write_text(content, encoding="utf-8")
    import json
    meta_path.write_text(json.dumps({
        "id": file_id, "tool": tool, "tool_call_id": tool_call_id,
        "size": size, "lines": len(lines), "created": time.time(),
    }, ensure_ascii=False))

    # Build preview: head + marker + tail
    head_lines = max(1, max_lines // 2)
    tail_lines = max(1, max_lines - head_lines)
    head = "\n".join(lines[:head_lines]) if head_lines > 0 else ""
    tail = "\n".join(lines[-tail_lines:]) if tail_lines > 0 else ""
    marker = (f"\n\n... output truncated; "
              f"full content available at {content_path.resolve()} ...\n\n")
    return f"{head}{marker}{tail}"


def cleanup(max_age_days: int = RETENTION_DAYS) -> int:
    """Remove tool-output files older than max_age_days. Returns count removed."""
    store = _storage_root()
    if not store.exists():
        return 0
    now = time.time()
    removed = 0
    for f in store.iterdir():
        if f.suffix in (".txt", ".json") and f.is_file():
            if now - f.stat().st_mtime > max_age_days * 86400:
                f.unlink()
                removed += 1
    return removed
