"""Skill 发现、解析与格式化。

Skill 位于以下 SKILL.md 文件中，格式：
  ---
  name: my-skill
  description: Description for LLM to match against user queries.
  ---

  Skill body content — loaded by the agent on demand.

discover_skills() 扫描目录返回 SkillInfo 元数据列表（仅描述），
format_available_skills() 生成 <available_skills> XML 注入 system prompt，
load_skill_content() 按需加载 skill 全文。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SkillInfo:
    name: str
    description: str
    location: Path


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析 YAML 风格 frontmatter。返回 (headers, body)。"""
    m = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    if not m:
        return {}, text.strip()
    headers: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()
    return headers, m.group(2).strip()


def discover_skills(*paths: Path) -> list[SkillInfo]:
    """从目录列表中扫描 SKILL.md 文件，自动跳过不存在的目录。"""
    seen: set[str] = set()
    skills: list[SkillInfo] = []
    for d in paths:
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("SKILL.md")):
            try:
                text: str = f.read_text(encoding="utf-8")
            except OSError:
                continue
            headers, _ = _parse_frontmatter(text)
            name: str = headers.get("name", f.parent.name)
            desc: str = headers.get("description", "")
            if name in seen:
                continue
            seen.add(name)
            skills.append(SkillInfo(name=name, description=desc, location=f))
    return skills


def format_available_skills(skills: list[SkillInfo]) -> str:
    """生成 <available_skills> XML 块以注入 system prompt。"""
    if not skills:
        return ""
    lines: list[str] = ["<available_skills>"]
    for s in skills:
        lines.append("  <skill>")
        lines.append(f"    <name>{_escape_xml(s.name)}</name>")
        lines.append(f"    <description>{_escape_xml(s.description)}</description>")
        lines.append(f"    <location>{s.location}</location>")
        lines.append("  </skill>")
    lines.append("</available_skills>")
    return "\n".join(lines)


def load_skill_content(skill: SkillInfo) -> str:
    """读取 SKILL.md 并返回去除 frontmatter 后的正文。"""
    try:
        text: str = skill.location.read_text(encoding="utf-8")
    except OSError:
        return f"Error: cannot read {skill.location}"
    _, body = _parse_frontmatter(text)
    return body


def _escape_xml(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


__all__ = [
    "SkillInfo",
    "discover_skills",
    "format_available_skills",
    "load_skill_content",
]
