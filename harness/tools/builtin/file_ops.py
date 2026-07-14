"""文件操作工具：在沙箱工作区中读/写/列出文件。"""

import os
from pathlib import Path

from harness.core.types import tool
from harness.guardrails.validator import is_config_protected

WORKSPACE = os.environ.get("AHR_WORKSPACE", str(Path.home() / ".local" / "share" / "ahr" / "workspace"))


def _safe_workspace() -> str:
    os.makedirs(WORKSPACE, exist_ok=True)
    return os.path.abspath(WORKSPACE)


def _safe_path(path: str) -> tuple[str, str | None]:
    workspace = _safe_workspace()
    abs_path = os.path.abspath(os.path.join(workspace, path))
    if not abs_path.startswith(workspace):
        return abs_path, "Error: path traversal detected"
    return abs_path, None


@tool
def read_file(path: str) -> str:
    """读取文件内容。支持绝对路径和相对于工作区的路径。"""
    abs_path = os.path.abspath(path) if path.startswith("/") else os.path.abspath(os.path.join(_safe_workspace(), path))
    if not os.path.exists(abs_path):
        return f"Error: file not found: {path}"
    if not os.access(abs_path, os.R_OK):
        return f"Error: permission denied: {path}"
    with open(abs_path) as f:
        return f.read()


@tool
def write_file(path: str, content: str) -> str:
    """将内容写入沙箱工作区中的文件。"""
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
    """列出工作区根目录中的文件和目录。"""
    abs_path, err = _safe_path(path or ".")
    if err:
        return [err]
    if not os.path.exists(abs_path):
        return [f"Error: directory not found: {path or '.'}"]
    return os.listdir(abs_path)


@tool
def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Edit a file by replacing an exact string with a new string.

    old_string must be unique in the file. Provide enough context
    to uniquely identify the target. Supports absolute paths.
    """
    abs_path = os.path.abspath(path) if path.startswith("/") else os.path.abspath(os.path.join(_safe_workspace(), path))
    if not old_string:
        return "Error: old_string must not be empty"
    if is_config_protected(abs_path):
        return f"Error: editing protected path is not allowed: {path}"
    if not os.path.exists(abs_path):
        return f"Error: file not found: {path}"
    if not old_string:
        return "Error: old_string must not be empty"
    try:
        with open(abs_path) as f:
            content = f.read()
    except Exception as exc:
        return f"Error reading file: {exc}"
    count = content.count(old_string)
    if count == 0:
        return f"Error: old_string not found in {path}"
    if count > 1:
        return f"Error: old_string found {count} times in {path} — must be unique"
    new_content = content.replace(old_string, new_string, 1)
    try:
        with open(abs_path, "w") as f:
            f.write(new_content)
    except Exception as exc:
        return f"Error writing file: {exc}"
    return f"Replaced 1 occurrence in {path}"
