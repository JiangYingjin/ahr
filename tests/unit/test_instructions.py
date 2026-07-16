"""build_system_prompt: AGENTS.md + skills assembly."""
from pathlib import Path

from runtime.context import build_system_prompt


class TestBuildSystemPrompt:
    def test_default_without_files(self, tmp_path):
        r = build_system_prompt(tmp_path / "nonexistent.md", tmp_path / "nope")
        assert r == "You are a helpful AI agent with access to tools."

    def test_includes_agents_md(self, tmp_path):
        f = tmp_path / "AGENTS.md"
        f.write_text("You are a helpful agent.")
        r = build_system_prompt(f, tmp_path / "nope")
        assert "Instructions from:" in r
        assert "You are a helpful agent." in r
