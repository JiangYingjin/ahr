"""最小正交沙箱测试：4 维全覆盖，零重叠。

dim 1 — bwrap_available() 检测逻辑
dim 2 — sandbox_cmd() 构造命令结构
dim 3 — run_in_sandbox() 隔离执行
dim 4 — run_bash 启用 / 禁用 toggle
"""
from __future__ import annotations

from pathlib import Path

import pytest

from runtime.sandbox import bwrap_available, sandbox_cmd, run_in_sandbox
from runtime.settings import Settings
from runtime.tools.builtin.code_exec import run_bash

_call = lambda cmd: run_bash(command=cmd)


# ── dim 1: 检测 ──────────────────────────────────────────

def test_bwrap_detected() -> None:
    assert bwrap_available() is True


# ── dim 2: 命令结构 ──────────────────────────────────────

def test_sandbox_cmd_structure() -> None:
    cmd: list[str] = sandbox_cmd("echo hi", cwd="/workspace")
    assert cmd[0] == "bwrap"
    assert "--ro-bind" in cmd
    assert "--cap-drop" in cmd
    assert "--chdir" in cmd
    assert cmd[cmd.index("--chdir") + 1] == "/workspace"
    assert cmd[-3:] == ["bash", "-c", "echo hi"]


# ── dim 3: 隔离执行 ──────────────────────────────────────

def test_sandbox_isolates_fs(tmp_path: Path) -> None:
    ws: Path = tmp_path / "ws"
    ws.mkdir()
    from runtime.settings import settings as _orig
    ev = _orig.evolve(workspace=ws)
    import runtime.sandbox as sb
    import runtime.tools.builtin.code_exec as ce
    sb.settings = ev; ce.settings = ev
    try:
        r = run_in_sandbox(
            "touch /workspace/wrote.txt 2>&1; echo '---'; "
            "touch /usr/evil.txt 2>&1; echo '---'; "
            "ls /workspace/wrote.txt 2>&1"
        )
        assert "/workspace/wrote.txt" in r.stdout
        assert any(x in r.stdout for x in ("cannot touch", "Read-only", "Permission denied"))
    finally:
        sb.settings = _orig; ce.settings = _orig


def test_sandbox_network() -> None:
    r = run_in_sandbox("curl -s --max-time 5 -o /dev/null -w '%{http_code}' https://www.baidu.com")
    assert r.stdout.strip() == "200"


# ── dim 4: run_bash toggle ──────────────────────────────

def test_run_bash_sandbox_disabled() -> None:
    from runtime.settings import settings as _orig
    ev = _orig.evolve(sandbox_enabled=False)
    import runtime.tools.builtin.code_exec as ce
    import runtime.sandbox as sb
    ce.settings = ev; sb.settings = ev
    try:
        out: str = _call("echo hello-direct")
        assert "hello-direct" in out
    finally:
        ce.settings = _orig; sb.settings = _orig


def test_run_bash_sandbox_enabled(tmp_path: Path) -> None:
    ws: Path = tmp_path / "ws"
    ws.mkdir()
    from runtime.settings import settings as _orig
    ev = _orig.evolve(sandbox_enabled=True, workspace=ws)
    import runtime.tools.builtin.code_exec as ce
    import runtime.sandbox as sb
    ce.settings = ev; sb.settings = ev
    try:
        out: str = _call("echo hello-sandbox; touch /usr/test 2>&1")
        assert "hello-sandbox" in out
        assert any(x in out for x in ("cannot touch", "Read-only", "Permission denied"))
    finally:
        ce.settings = _orig; sb.settings = _orig
