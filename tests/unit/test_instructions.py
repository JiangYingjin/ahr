"""build_agent_instructions: AGENTS.md loading."""
from runtime.context import build_agent_instructions


class TestBuildAgentInstructions:
    def test_empty(self):
        assert build_agent_instructions([]) == ""

    def test_single_file(self, tmp_path):
        f = tmp_path / "AGENTS.md"
        f.write_text("You are a helpful agent.")
        r = build_agent_instructions([f])
        assert "Instructions from:" in r and "You are a helpful agent." in r
