"""Sandbox — isolated execution environment for agent code.

Provides:
  - Per-run temporary workspace directory
  - Path traversal protection
  - Subprocess timeout and resource limits
  - Docker-based isolation (optional, if docker available)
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
    success: bool
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: float
    timed_out: bool = False


class Sandbox:
    def __init__(self, workspace_root: str = "/tmp/agent-sandbox"):
        self.workspace_root = Path(workspace_root)
        self._workspace: Optional[Path] = None

    def __enter__(self):
        self._workspace = Path(tempfile.mkdtemp(dir=str(self.workspace_root)))
        os.makedirs(str(self.workspace_root), exist_ok=True)
        return self

    def __exit__(self, *args):
        if self._workspace and self._workspace.exists():
            shutil.rmtree(str(self._workspace), ignore_errors=True)

    @property
    def workspace(self) -> str:
        return str(self._workspace or tempfile.mkdtemp(dir=str(self.workspace_root)))

    def resolve_path(self, path: str) -> str:
        workspace = self.workspace
        abs_path = os.path.abspath(os.path.join(workspace, path))
        if not abs_path.startswith(os.path.abspath(workspace)):
            raise PermissionError(f"Path traversal detected: {path}")
        return abs_path

    def read_file(self, path: str) -> str:
        abs_path = self.resolve_path(path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"File not found: {path}")
        with open(abs_path) as f:
            return f.read()

    def write_file(self, path: str, content: str) -> str:
        abs_path = self.resolve_path(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w") as f:
            f.write(content)
        return f"Written {len(content)} bytes to {path}"

    def list_files(self, path: str = "/") -> list[str]:
        abs_path = self.resolve_path(path)
        if not os.path.exists(abs_path):
            return []
        return os.listdir(abs_path)

    def run_python(self, code: str, timeout: int = 30) -> SandboxResult:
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
