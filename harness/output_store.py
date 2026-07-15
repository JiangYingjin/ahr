"""Tool output storage — 超限输出写入磁盘，返回头尾预览 + 路径引用。"""

import uuid
from pathlib import Path


def truncate(content: str, tool: str = "", tool_call_id: str = "",
             max_lines: int = 2000, max_bytes: int = 50 * 1024) -> str:
    lines = content.split("\n")
    if len(lines) <= max_lines and len(content.encode("utf-8")) <= max_bytes:
        return content
    store = Path(__import__("os").environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr"))) / "tool-output"
    store.mkdir(parents=True, exist_ok=True)
    fp = store / f"{uuid.uuid4().hex[:16]}.txt"
    fp.write_text(content, encoding="utf-8")
    hl = max(1, max_lines // 2)
    head = "\n".join(lines[:hl])
    tail = "\n".join(lines[-hl:]) if hl * 2 < len(lines) else ""
    marker = f"\n\n... output truncated ({len(lines)} lines, {len(content.encode('utf-8'))} bytes); full content at {fp.resolve()} ...\n\n"
    return f"{head}{marker}{tail}" if tail else f"{head}{marker}"
