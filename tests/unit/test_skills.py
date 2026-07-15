"""Skills: frontmatter parse, discover, format, content load."""
from pathlib import Path

from runtime.skills import SkillInfo, _parse_frontmatter, discover_skills, format_available_skills, load_skill_content


class TestParseFrontmatter:
    def test_with_frontmatter(self):
        text = "---\nname: test-skill\ndescription: Does X.\n---\n\nBody content."
        h, body = _parse_frontmatter(text)
        assert h["name"] == "test-skill" and h["description"] == "Does X." and body == "Body content."

    def test_without_frontmatter(self):
        assert _parse_frontmatter("Just content.") == ({}, "Just content.")


class TestDiscoverSkills:
    def test_basic(self, tmp_path):
        d = tmp_path / "skills" / "my-skill"
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text("---\nname: my-skill\ndescription: Does X.\n---\n\nBody.")
        skills = discover_skills([d.parent])
        assert len(skills) == 1 and skills[0].name == "my-skill"

    def test_dedup(self, tmp_path):
        for p in (tmp_path / "a", tmp_path / "b"):
            p.mkdir(parents=True)
            (p / "SKILL.md").write_text("---\nname: same\ndescription: x\n---\n\nBody.")
        assert len(discover_skills([tmp_path / "a", tmp_path / "b"])) == 1

    def test_fallback_name(self, tmp_path):
        d = tmp_path / "skills" / "my-skill"
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text("No frontmatter.")
        assert discover_skills([d.parent])[0].name == "my-skill"


class TestFormatAvailableSkills:
    def test_empty(self):
        assert format_available_skills([]) == ""

    def test_basic(self):
        s = [SkillInfo(name="a&b", description="<script>", location=Path("/x"))]
        r = format_available_skills(s)
        assert "&amp;" in r and "&lt;script&gt;" in r and "<name>a&amp;b</name>" in r


class TestLoadSkillContent:
    def test_strips_frontmatter(self, tmp_path):
        f = tmp_path / "SKILL.md"
        f.write_text("---\nname: x\n---\n\nReal content.")
        assert load_skill_content(SkillInfo("x", "", f)) == "Real content."

    def test_without_frontmatter(self, tmp_path):
        f = tmp_path / "SKILL.md"
        f.write_text("Just content.")
        assert load_skill_content(SkillInfo("x", "", f)) == "Just content."
