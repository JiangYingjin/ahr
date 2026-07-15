"""Skill 加载工具：按名称加载 skill 全文。"""
from __future__ import annotations

from runtime.core.types import tool, ToolInfo
from runtime.skills import SkillInfo, load_skill_content


def make_skill_tool(skills: list[SkillInfo]) -> ToolInfo:
    """创建 load_skill 工具。闭包捕获 skills 列表，匹配后返回 frontmatter 去除后的正文。"""
    @tool
    async def load_skill(name: str) -> str:
        """Load a skill's full instructions by name.

        Args:
            name: The name of the skill to load from <available_skills>.
        """
        for s in skills:
            if s.name == name:
                return load_skill_content(s)
        names: list[str] = [s.name for s in skills]
        return f"Skill '{name}' not found. Available: {', '.join(names)}" if names else "No skills available."
    return load_skill
