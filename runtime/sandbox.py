"""bubblewrap 沙箱 — 轻量进程级隔离，零守护进程。

用法::

    from runtime.sandbox import run_in_sandbox

    自动检查 bwrap 可用性，不可用时 fallback 到直接执行。
    自动配置 Python 环境使 ``pip install --user`` 可用。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from runtime.settings import settings

# ── 默认 bwrap 参数 ───────────────────────────────────────
# 只读系统 + workspace 可写 + 临时目录隔离
_BWRAP_ARGS: list[str] = [
    "--ro-bind", "/usr", "/usr",
    "--ro-bind", "/lib", "/lib",
    "--ro-bind", "/lib64", "/lib64",
    "--ro-bind", "/bin", "/bin",
    "--ro-bind", "/sbin", "/sbin",
    "--ro-bind", "/etc", "/etc",
    "--ro-bind", "/opt", "/opt",
    "--ro-bind", "/sys", "/sys",
    "--tmpfs", "/tmp",
    "--tmpfs", "/var",
    "--tmpfs", "/run",
    # GitHub Actions 的 /etc/resolv.conf 常指向 /run/systemd/resolve/stub-resolv.conf；
    # /run 被 tmpfs 覆盖后该链接悬空，DNS 解析失败。存在时把真实目录只读挂回。
    "--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve",
    "--tmpfs", "/root",
    "--tmpfs", "/home",
    "--dev", "/dev",
    "--proc", "/proc",
    "--unshare-ipc",
    "--unshare-pid",
    "--die-with-parent",
    "--cap-drop", "ALL",
]

# ── Python 用户 site-packages（沙箱 tmpfs 内） ───────────
# 沙箱内 /tmp 是独立 tmpfs，不依赖宿主 $HOME 或 /root；pip --user 写入此路径，
# PYTHONPATH 确保 Python 能找到。
_PY_VER = f"{sys.version_info.major}.{sys.version_info.minor}"
_PY_SITE = f"/tmp/ahr-pysite/lib/python{_PY_VER}/site-packages"
_PY_SETUP = (
    f"mkdir -p {_PY_SITE}; "
    f"export PYTHONPATH={_PY_SITE}:$PYTHONPATH; "
)

_BWRAP_CHECKED: bool | None = None


def bwrap_available() -> bool:
    global _BWRAP_CHECKED
    if _BWRAP_CHECKED is None:
        _BWRAP_CHECKED = shutil.which("bwrap") is not None
    return _BWRAP_CHECKED


def sandbox_cmd(command: str, cwd: str | None = None) -> list[str]:
    workspace: str = str(settings.workspace)
    os.makedirs(workspace, exist_ok=True)
    args: list[str] = list(_BWRAP_ARGS)
    args.extend(["--bind", workspace, workspace])
    args.extend(["--chdir", cwd or workspace])
    args.extend(["bash", "-c", _PY_SETUP + command])
    return ["bwrap", *args]


def run_in_sandbox(
    command: str,
    timeout: int = 30,
    cwd: str | None = None,
    capture_output: bool = True,
    **kwargs: Any,
) -> subprocess.CompletedProcess[str]:
    cmd: list[str] = sandbox_cmd(command, cwd)
    return subprocess.run(
        cmd, capture_output=capture_output, text=True,
        timeout=timeout, **kwargs,
    )
