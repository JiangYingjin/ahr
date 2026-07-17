"""代码执行工具：在沙箱工作区中执行 shell/Python 命令。

sandbox_enabled 时命令在 bubblewrap 隔离中执行。
"""
from __future__ import annotations

import os
import subprocess

from runtime.core.types import tool, ToolInfo
from runtime.sandbox import bwrap_available, run_in_sandbox
from runtime.settings import settings


@tool
def run_bash(command: str, timeout: int | None = None, cwd: str | None = None) -> str:
    """Execute a shell command in the sandbox workspace.
    Warning: dangerous commands are blocked by DenyListHook.

    Args:
        command: Shell command to execute.
        timeout: Timeout in seconds (default: 30).
        cwd: Working directory (default: workspace root).
    """
    _workspace = str(settings.workspace)
    os.makedirs(_workspace, exist_ok=True)
    try:
        timeout_val: int = int(timeout) if timeout is not None else 30
        use_sandbox: bool = settings.sandbox_enabled and bwrap_available()
        if use_sandbox:
            result: subprocess.CompletedProcess[str] = run_in_sandbox(
                command, timeout=timeout_val, cwd=cwd or _workspace,
            )
        else:
            result = subprocess.run(
                ["bash", "-c", command],
                capture_output=True, text=True,
                timeout=timeout_val,
                cwd=cwd or _workspace,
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
