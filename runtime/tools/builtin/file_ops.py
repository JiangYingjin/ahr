"""文件操作工具：在沙箱工作区中读/写/列出文件。"""

from __future__ import annotations

import os
from pathlib import Path

from runtime.core.types import tool
from runtime.guardrails import is_config_protected

WORKSPACE: str = os.environ.get("AHR_WORKSPACE", str(Path.home() / ".local" / "share" / "ahr" / "workspace"))


def _safe_workspace() -> str:
    os.makedirs(WORKSPACE, exist_ok=True)
    return os.path.abspath(WORKSPACE)


def _safe_path(path: str) -> tuple[str, str | None]:
    workspace: str = _safe_workspace()
    abs_path: str = os.path.abspath(os.path.join(workspace, path))
    if not abs_path.startswith(workspace):
        return abs_path, f"Error: path must be relative to workspace ({WORKSPACE})"
    return abs_path, None


@tool
def read_file(path: str) -> str:
    """Read file content. Supports absolute paths and workspace-relative paths.

    Args:
        path: Absolute path (e.g. /etc/hostname) or path relative to workspace.
    """
    abs_path: str = os.path.abspath(path) if path.startswith("/") else os.path.abspath(os.path.join(_safe_workspace(), path))
    if not os.path.exists(abs_path):
        return f"Error: file not found: {path}"
    if not os.access(abs_path, os.R_OK):
        return f"Error: permission denied: {path}"
    with open(abs_path) as f:
        return f.read()


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file inside the sandbox workspace.

    Args:
        path: Path relative to workspace (absolute paths denied for security).
        content: Text content to write.
    """
    abs_path: str
    err: str | None
    abs_path, err = _safe_path(path)
    if err:
        return err
    if is_config_protected(abs_path):
        return f"Error: writing to protected path is not allowed: {path}"
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w") as f:
        f.write(content)
    return f"Written {len(content)} bytes to {path}"


@tool
def list_directory(path: str = "") -> list[str]:
    """List files and directories in the workspace.

    Args:
        path: Directory path relative to workspace (default: root).
    """
    abs_path: str
    err: str | None
    abs_path, err = _safe_path(path or ".")
    if err:
        return [err]
    if not os.path.exists(abs_path):
        return [f"Error: directory not found: {path or '.'}"]
    return os.listdir(abs_path)


@tool
def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Edit a file by replacing an exact string match with new text.

    old_string must be unique in the file. Provide enough surrounding
    context to identify the target. Supports absolute paths.

    Args:
        path: Absolute path to the file.
        old_string: Exact text to find (must appear exactly once).
        new_string: Text to replace it with.
    """
    abs_path: str = os.path.abspath(path) if path.startswith("/") else os.path.abspath(os.path.join(_safe_workspace(), path))
    if not old_string:
        return "Error: old_string must not be empty"
    if is_config_protected(abs_path):
        return f"Error: editing protected path is not allowed: {path}"
    if not os.path.exists(abs_path):
        return f"Error: file not found: {path}"
    try:
        with open(abs_path) as f:
            content: str = f.read()
    except Exception as exc:
        return f"Error reading file: {exc}"
    count: int = content.count(old_string)
    if count == 0:
        return f"Error: old_string not found in {path}"
    if count > 1:
        return f"Error: old_string found {count} times in {path} — must be unique"
    new_content: str = content.replace(old_string, new_string, 1)
    try:
        with open(abs_path, "w") as f:
            f.write(new_content)
    except Exception as exc:
        return f"Error writing file: {exc}"
    return f"Replaced 1 occurrence in {path}"
