"""经验库存储：~/.ahr/evolve/ 下的 JSONL 与 proposal 快照。

文件系统 + JSONL，零外部依赖；经验条目只追加，不原地修改。
"""
from __future__ import annotations

import json
from pathlib import Path

from runtime.settings import settings
from runtime.evolve.models import ExperienceEntry, HarnessChange


def evolve_dir(base: Path | None = None) -> Path:
    """经验库根目录，默认 ``~/.ahr/evolve``。"""
    root = base or (settings.ahr_dir / "evolve")
    root.mkdir(parents=True, exist_ok=True)
    return root


def library_path(base: Path | None = None) -> Path:
    return evolve_dir(base) / "library.jsonl"


def append_entry(entry: ExperienceEntry, base: Path | None = None) -> Path:
    """追加一条经验，返回 library 路径。"""
    path = library_path(base)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_entries(domain: str | None = None, base: Path | None = None) -> list[ExperienceEntry]:
    """读取经验条目；可按 domain 过滤。坏行跳过，不让一条脏数据阻塞整个库。"""
    path = library_path(base)
    if not path.exists():
        return []
    entries: list[ExperienceEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = ExperienceEntry.from_dict(json.loads(line))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if domain and entry.domain != domain:
            continue
        entries.append(entry)
    return entries


def summarize_for_prompt(domain: str, limit: int = 5, base: Path | None = None) -> str:
    """把最近 N 条「采用」的经验压成可注入 system prompt 的短文本。"""
    adopted = [e for e in load_entries(domain=domain, base=base) if e.probe.adopted]
    adopted = adopted[-limit:]
    if not adopted:
        return ""
    lines = [f"- {e.lesson}" for e in adopted if e.lesson]
    return "\n".join(lines)


def save_proposal(change: HarnessChange, base: Path | None = None) -> Path:
    """保存 proposal 快照到 ``evolve/proposals/<change_id>.json``。"""
    path = evolve_dir(base) / "proposals" / f"{change.change_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(change.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_proposal(path: str | Path) -> HarnessChange:
    """从 proposal 快照或 JSON 文本加载改动。"""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return HarnessChange.from_dict(data)