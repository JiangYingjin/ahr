"""Live smoke tests — real LLM, structure-only assertions.

These tests require a working LLM backend. They are:
  - Non-deterministic (LLM output varies)
  - Only check event STRUCTURE, not content/tools
  - Skipped with --no-smoke flag
  - Only these run with --smoke-only flag

This is the ONLY e2e test file that makes real LLM calls.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.framework.assertions import assert_events_jsonl_integrity



def run_ahr(prompt: str, timeout: int = 120) -> tuple[str, int, str | None]:
    """Run ahr with the given prompt. Returns (output, exit_code, jsonl_path)."""
    proc = subprocess.Popen(
        ["ahr", "run", prompt],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    out_lines = []
    for line in proc.stdout:
        out_lines.append(line)
    proc.wait()
    out = "".join(out_lines)

    jsonl_path = None
    for line in out_lines:
        if "jsonl:" in line:
            jsonl_path = line.split("jsonl:")[-1].strip()
            break

    return out, proc.returncode, jsonl_path


class TestLiveSmoke:
    """Structure-only smoke tests with real LLM."""

    @pytest.mark.smoke
    def test_basic_reply_structure(self):
        """Simple text reply: verify events.jsonl structure, not content."""
        out, rc, jsonl_path = run_ahr("输出hello")
        assert rc == 0, f"ahr run failed (exit={rc})"
        assert jsonl_path, "No jsonl path in output"
        assert_events_jsonl_integrity(Path(jsonl_path))

    @pytest.mark.smoke
    def test_file_ops_structure(self):
        """write_file: verify structure (tool may vary)."""
        out, rc, jsonl_path = run_ahr("写hello到test.txt")
        assert rc == 0, f"ahr run failed (exit={rc})"
        assert jsonl_path, "No jsonl path in output"
        assert_events_jsonl_integrity(Path(jsonl_path))

    @pytest.mark.smoke
    def test_shell_structure(self):
        """run_bash-like task: verify structure."""
        out, rc, jsonl_path = run_ahr("用bash看看当前目录")
        assert rc == 0, f"ahr run failed (exit={rc})"
        assert jsonl_path, "No jsonl path in output"
        assert_events_jsonl_integrity(Path(jsonl_path))
