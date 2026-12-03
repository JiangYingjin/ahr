"""文件式记忆存储：~/.ahr/memory/<domain>/。

结构：
  index.md        L0：一句话摘要 + 条目列表（可注入 system prompt）
  overview.md     L1：本 domain 概览（项目背景、稳定偏好）
  entries/*.md    L2：单条记忆全文（frontmatter + 正文）

设计见 docs/proposals/ahr/evolution/phase-3-memory-and-exporters.md。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from runtime.settings import settings


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^\w\-]+", "-", name.strip(), flags=re.UNICODE).strip("-")
    return cleaned or "memory"


@dataclass
class MemoryEntry:
    name: str
    description: str
    body: str
    domain: str = "general"
    created: str = ""
    source_run: str = ""
    confidence: str = "medium"

    def to_markdown(self) -> str:
        lines = [
            "---",
            f"name: {self.name}",
            f"description: {self.description}",
            f"created: {self.created}",
            f"source_run: {self.source_run}",
            f"confidence: {self.confidence}",
            "---",
            "",
            self.body.strip(),
            "",
        ]
        return "\n".join(lines)


def memory_root(base: Path | None = None) -> Path:
    return base or (settings.ahr_dir / "memory")


def domain_dir(domain: str, base: Path | None = None) -> Path:
    root = memory_root(base) / (domain or "general")
    (root / "entries").mkdir(parents=True, exist_ok=True)
    return root


def add_entry(entry: MemoryEntry, base: Path | None = None) -> Path:
    """写入单条记忆并刷新 L0 索引。同名条目覆盖（旧内容不保留，靠 git/备份）。"""
    if not entry.created:
        entry.created = datetime.now().astimezone().isoformat()
    path = domain_dir(entry.domain, base) / "entries" / f"{_slug(entry.name)}.md"
    path.write_text(entry.to_markdown(), encoding="utf-8")
    rebuild_index(entry.domain, base)
    return path


def _parse_entry(path: Path, domain: str) -> MemoryEntry | None:
    text = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            for line in parts[1].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = parts[2].strip()
    name = meta.get("name") or path.stem
    return MemoryEntry(
        name=name,
        description=meta.get("description", ""),
        body=body,
        domain=domain,
        created=meta.get("created", ""),
        source_run=meta.get("source_run", ""),
        confidence=meta.get("confidence", "medium"),
    )


def list_entries(domain: str = "general", base: Path | None = None) -> list[MemoryEntry]:
    d = domain_dir(domain, base) / "entries"
    entries: list[MemoryEntry] = []
    for path in sorted(d.glob("*.md")):
        entry = _parse_entry(path, domain)
        if entry is not None:
            entries.append(entry)
    return entries


def get_entry(name: str, domain: str = "general", base: Path | None = None) -> MemoryEntry | None:
    path = domain_dir(domain, base) / "entries" / f"{_slug(name)}.md"
    return _parse_entry(path, domain) if path.exists() else None


def remove_entry(name: str, domain: str = "general", base: Path | None = None) -> bool:
    path = domain_dir(domain, base) / "entries" / f"{_slug(name)}.md"
    if not path.exists():
        return False
    path.unlink()
    rebuild_index(domain, base)
    return True


def rebuild_index(domain: str = "general", base: Path | None = None) -> Path:
    """从 entries 重建 L0 index.md（按 created 排序，最新的在后）。"""
    d = domain_dir(domain, base)
    entries = list_entries(domain, base)
    lines = [f"# Memory: {domain}", ""]
    if not entries:
        lines.append("_（暂无记忆）_")
    for e in entries:
        link = f"entries/{_slug(e.name)}.md"
        lines.append(f"- {e.created[:10] or '----'} [{e.name}]({link}): {e.description}")
    lines.append("")
    path = d / "index.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def abstract(domain: str = "general", base: Path | None = None) -> str:
    """L0 文本：index.md 内容（不存在则空）。"""
    path = domain_dir(domain, base) / "index.md"
    if not path.exists():
        rebuild_index(domain, base)
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def overview(domain: str = "general", base: Path | None = None) -> str:
    """L1 文本：overview.md 内容（不存在则空）。"""
    path = domain_dir(domain, base) / "overview.md"
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def write_overview(text: str, domain: str = "general", base: Path | None = None) -> Path:
    path = domain_dir(domain, base) / "overview.md"
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def memory_prompt(domain: str = "general", mode: str = "abstract",
                  base: Path | None = None) -> str:
    """按注入模式返回记忆文本：off / abstract / overview。"""
    if mode == "off":
        return ""
    if mode == "overview":
        parts = [abstract(domain, base), overview(domain, base)]
        return "\n\n".join(p for p in parts if p)
    return abstract(domain, base)


def to_dict(entry: MemoryEntry) -> dict[str, Any]:
    return {
        "name": entry.name,
        "description": entry.description,
        "body": entry.body,
        "domain": entry.domain,
        "created": entry.created,
        "source_run": entry.source_run,
        "confidence": entry.confidence,
    }