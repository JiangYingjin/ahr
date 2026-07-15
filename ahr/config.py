"""ahr 配置路径解析 — ~/.ahr 约定。"""
from __future__ import annotations

from pathlib import Path

AHR_DIR: Path = Path.home() / ".ahr"


def resolve_agents_paths() -> list[Path]:
    """返回 ~/.ahr/AGENTS.md（若存在）。"""
    p: Path = AHR_DIR / "AGENTS.md"
    return [p] if p.exists() else []


def resolve_skills_dirs() -> list[Path]:
    """返回 ~/.ahr/skills/（若存在）。"""
    p: Path = AHR_DIR / "skills"
    return [p] if p.is_dir() else []


__all__ = ["resolve_agents_paths", "resolve_skills_dirs"]
