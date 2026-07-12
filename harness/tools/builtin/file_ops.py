import os
from pathlib import Path
from harness.core.types import tool

WORKSPACE = os.environ.get("AHR_WORKSPACE", str(Path.home() / ".local" / "share" / "ahr" / "workspace"))

# 禁止写入/修改的路径（配置文件、密钥等）
PROTECTED_PATTERNS = [
    "pyproject.toml", ".env", ".env.*",
    "~/.config/agent-harness/", "~/.config/kilo/",
    "mcp-config.json", "kilo.json",
    ".git/", ".gitignore",
]


def _safe_workspace() -> str:
    os.makedirs(WORKSPACE, exist_ok=True)
    return os.path.abspath(WORKSPACE)


def _check_protected(path: str) -> str | None:
    abs_path = os.path.abspath(path)
    for pat in PROTECTED_PATTERNS:
        if pat in abs_path or path.endswith(pat.strip("*")):
            return f"Error: writing to protected path is not allowed: {path}"
    return None


def _safe_path(path: str) -> tuple[str, str | None]:
    """Return (absolute_path, error_message)."""
    workspace = _safe_workspace()
    abs_path = os.path.abspath(os.path.join(workspace, path))
    if not abs_path.startswith(workspace):
        return abs_path, "Error: path traversal detected"
    return abs_path, None


@tool
def read_file(path: str) -> str:
    """Read the contents of a file from the sandbox workspace."""
    abs_path, err = _safe_path(path)
    if err:
        return err
    if not os.path.exists(abs_path):
        return f"Error: file not found: {path}"
    with open(abs_path) as f:
        return f.read()


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file in the sandbox workspace."""
    abs_path, err = _safe_path(path)
    if err:
        return err
    protected = _check_protected(abs_path)
    if protected:
        return protected
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w") as f:
        f.write(content)
    return f"Written {len(content)} bytes to {path}"


@tool
def list_directory(path: str = "") -> list[str]:
    """List files and directories in the workspace root."""
    abs_path, err = _safe_path(path or ".")
    if err:
        return [err]
    if not os.path.exists(abs_path):
        return [f"Error: directory not found: {path or '.'}"]
    return os.listdir(abs_path)

