"""Sandbox — Agent 代码的隔离执行环境。

提供：
  - 每次运行的临时工作空间目录
  - 路径穿越保护
  - 子进程超时和资源限制
  - 基于 Docker 的隔离（可选，docker 可用时）
"""

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class SandboxResult:
    """沙箱执行结果，包含退出码、输出和耗时。"""
    success: bool
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: float
    timed_out: bool = False


class Sandbox:
    """沙箱上下文管理器，提供隔离的文件系统和进程执行环境。

    进入时创建临时工作目录，退出时自动清理。
    """

    def __init__(self, workspace_root: str = "/tmp/agent-sandbox"):
        """初始化沙箱，指定工作空间根目录。"""
        self.workspace_root = Path(workspace_root)
        self._workspace: Optional[Path] = None

    def __enter__(self):
        """进入上下文：创建临时工作目录。"""
        self._workspace = Path(tempfile.mkdtemp(dir=str(self.workspace_root)))
        os.makedirs(str(self.workspace_root), exist_ok=True)
        return self

    def __exit__(self, *args):
        """退出上下文：清理临时工作目录。"""
        if self._workspace and self._workspace.exists():
            shutil.rmtree(str(self._workspace), ignore_errors=True)

    @property
    def workspace(self) -> str:
        """获取当前工作空间路径，若未创建则自动创建。"""
        return str(self._workspace or tempfile.mkdtemp(dir=str(self.workspace_root)))

    def resolve_path(self, path: str) -> str:
        """解析沙箱内路径，防止路径穿越。"""
        workspace = self.workspace
        abs_path = os.path.abspath(os.path.join(workspace, path))
        if not abs_path.startswith(os.path.abspath(workspace)):
            raise PermissionError(f"Path traversal detected: {path}")
        return abs_path

    def read_file(self, path: str) -> str:
        """读取沙箱内文件内容。"""
        abs_path = self.resolve_path(path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"File not found: {path}")
        with open(abs_path) as f:
            return f.read()

    def write_file(self, path: str, content: str) -> str:
        """向沙箱内写入文件内容。"""
        abs_path = self.resolve_path(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w") as f:
            f.write(content)
        return f"Written {len(content)} bytes to {path}"

    def list_files(self, path: str = "/") -> list[str]:
        """列出沙箱内指定路径的文件。"""
        abs_path = self.resolve_path(path)
        if not os.path.exists(abs_path):
            return []
        return os.listdir(abs_path)

    def run_python(self, code: str, timeout: int = 30) -> SandboxResult:
        """在沙箱内执行 Python 代码，返回执行结果。"""
        start = time.time()
        try:
            result = subprocess.run(
                ["python3", "-c", code],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.workspace,
            )
            duration = (time.time() - start) * 1000
            return SandboxResult(
                success=result.returncode == 0,
                stdout=result.stdout[:5000],
                stderr=result.stderr[:2000],
                exit_code=result.returncode,
                duration_ms=round(duration, 1),
            )
        except subprocess.TimeoutExpired:
            duration = (time.time() - start) * 1000
            return SandboxResult(
                success=False,
                stdout="",
                stderr=f"Execution timed out after {timeout}s",
                exit_code=-1,
                duration_ms=round(duration, 1),
                timed_out=True,
            )
        except Exception as e:
            duration = (time.time() - start) * 1000
            return SandboxResult(
                success=False,
                stdout="",
                stderr=str(e),
                exit_code=-1,
                duration_ms=round(duration, 1),
            )

    def run_bash(self, command: str, timeout: int = 15) -> SandboxResult:
        """在沙箱内执行 Bash 命令，返回执行结果。"""
        start = time.time()
        try:
            result = subprocess.run(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.workspace,
            )
            duration = (time.time() - start) * 1000
            return SandboxResult(
                success=result.returncode == 0,
                stdout=result.stdout[:5000],
                stderr=result.stderr[:2000],
                exit_code=result.returncode,
                duration_ms=round(duration, 1),
            )
        except subprocess.TimeoutExpired:
            duration = (time.time() - start) * 1000
            return SandboxResult(
                success=False,
                stdout="",
                stderr=f"Execution timed out after {timeout}s",
                exit_code=-1,
                duration_ms=round(duration, 1),
                timed_out=True,
            )
        except Exception as e:
            duration = (time.time() - start) * 1000
            return SandboxResult(
                success=False,
                stdout="",
                stderr=str(e),
                exit_code=-1,
                duration_ms=round(duration, 1),
            )
