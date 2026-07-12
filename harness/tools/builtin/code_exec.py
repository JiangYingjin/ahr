import os
import subprocess
from pathlib import Path
from typing import Optional
from harness.core.types import tool

WORKSPACE = os.environ.get("AHR_WORKSPACE", str(Path.home() / ".local" / "share" / "ahr" / "workspace"))


@tool
def run_bash(command: str, timeout: Optional[int] = None, cwd: Optional[str] = None) -> str:
    """Execute a shell command in the sandbox workspace.
    WARNING: dangerous commands are blocked by DenyListHook."""
    os.makedirs(WORKSPACE, exist_ok=True)
    try:
        timeout_val = int(timeout) if timeout is not None else 30
        result = subprocess.run(
            ["bash", "-c", command],
            capture_output=True, text=True,
            timeout=timeout_val,
            cwd=cwd or WORKSPACE,
        )
        output = ""
        if result.stdout:
            output += f"stdout:\n{result.stdout}"
        if result.stderr:
            output += f"\nstderr:\n{result.stderr}"
        return output or f"(exit code {result.returncode})"
    except subprocess.TimeoutExpired:
        return f"Error: execution timed out after {timeout_val}s"
    except Exception as e:
        return f"Error: {e}"
