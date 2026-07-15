"""代码执行工具：在沙箱工作区中执行 shell/Python 命令。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from runtime.core.types import tool, ToolInfo

WORKSPACE: str = os.environ.get("AHR_WORKSPACE", str(Path.home() / ".local" / "share" / "ahr" / "workspace"))


@tool
def run_bash(command: str, timeout: int | None = None, cwd: str | None = None) -> str:
    """Execute a shell command in the sandbox workspace.
    Warning: dangerous commands are blocked by DenyListHook.

    Args:
        command: Shell command to execute.
        timeout: Timeout in seconds (default: 30).
        cwd: Working directory (default: workspace root).
    """
    os.makedirs(WORKSPACE, exist_ok=True)
    try:
        timeout_val: int = int(timeout) if timeout is not None else 30
        result: subprocess.CompletedProcess[str] = subprocess.run(
            ["bash", "-c", command],
            capture_output=True, text=True,
            timeout=timeout_val,
            cwd=cwd or WORKSPACE,
        )
        output: str = ""
        if result.stdout:
            output += f"stdout:\n{result.stdout}"
        if result.stderr:
            output += f"\nstderr:\n{result.stderr}"
        return output or f"(exit code {result.returncode})"
    except subprocess.TimeoutExpired:
        return f"Error: execution timed out after {timeout_val}s"
    except Exception as e:
        return f"Error: {e}"


run_python: ToolInfo = run_bash
"""Alias for backward compatibility: examples import run_python."""
