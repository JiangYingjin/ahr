"""文件操作工具：在沙箱工作区中读/写/列出文件。"""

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
    """确保工作区目录存在并返回绝对路径。"""
    os.makedirs(WORKSPACE, exist_ok=True)
    return os.path.abspath(WORKSPACE)


def _check_protected(path: str) -> str | None:
    """检查路径是否在受保护列表内。"""
    abs_path = os.path.abspath(path)
    for pat in PROTECTED_PATTERNS:
        if pat in abs_path or path.endswith(pat.strip("*")):
            return f"Error: writing to protected path is not allowed: {path}"
    return None


def _safe_path(path: str) -> tuple[str, str | None]:
    """返回 (绝对路径, 错误信息)。"""
    workspace = _safe_workspace()
    abs_path = os.path.abspath(os.path.join(workspace, path))
    if not abs_path.startswith(workspace):
        return abs_path, "Error: path traversal detected"
    return abs_path, None


@tool
def read_file(path: str) -> str:
    """从沙箱工作区读取文件内容。"""
    abs_path, err = _safe_path(path)
    if err:
        return err
    if not os.path.exists(abs_path):
        return f"Error: file not found: {path}"
    with open(abs_path) as f:
        return f.read()


@tool
def write_file(path: str, content: str) -> str:
    """将内容写入沙箱工作区中的文件。"""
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
    """列出工作区根目录中的文件和目录。"""
    abs_path, err = _safe_path(path or ".")
    if err:
        return [err]
    if not os.path.exists(abs_path):
        return [f"Error: directory not found: {path or '.'}"]
    return os.listdir(abs_path)
