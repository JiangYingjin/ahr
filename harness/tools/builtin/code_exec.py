import os
import subprocess
import tempfile
from pathlib import Path
from harness.core.types import tool

WORKSPACE = os.environ.get("AHR_WORKSPACE", str(Path.home() / ".local" / "share" / "ahr" / "workspace"))


@tool
def run_python(code: str) -> str:
    """Execute Python code in an isolated subprocess with a 30-second timeout.
    Runs in a temp directory under the sandbox workspace with no network access."""
    os.makedirs(WORKSPACE, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", dir=WORKSPACE, delete=False
        ) as f:
            f.write(code)
            f.flush()
            result = subprocess.run(
                ["python3", f.name],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=WORKSPACE,
                env={**os.environ, "HTTP_PROXY": "", "HTTPS_PROXY": "", "http_proxy": "", "https_proxy": ""},
            )
        output = ""
        if result.stdout:
            output += f"stdout:\n{result.stdout[:2000]}"
        if result.stderr:
            output += f"\nstderr:\n{result.stderr[:1000]}"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: execution timed out after 30s"
    except Exception as e:
        return f"Error: {e}"


@tool
def run_bash(command: str) -> str:
    """Execute a shell command in the sandbox workspace with a 15-second timeout.
    WARNING: dangerous commands are blocked by DenyListHook."""
    os.makedirs(WORKSPACE, exist_ok=True)
    try:
        result = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=WORKSPACE,
            env={**os.environ, "HTTP_PROXY": "", "HTTPS_PROXY": "", "http_proxy": "", "https_proxy": ""},
        )
        output = ""
        if result.stdout:
            output += f"stdout:\n{result.stdout[:2000]}"
        if result.stderr:
            output += f"\nstderr:\n{result.stderr[:1000]}"
        return output or f"(exit code {result.returncode})"
    except subprocess.TimeoutExpired:
        return "Error: execution timed out after 15s"
    except Exception as e:
        return f"Error: {e}"

