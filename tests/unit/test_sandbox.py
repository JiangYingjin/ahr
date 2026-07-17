"""最小正交沙箱测试：7 维全覆盖，零重叠。

dim 1 — bwrap_available() 检测逻辑
dim 2 — sandbox_cmd() 构造命令结构
dim 3 — run_in_sandbox() 隔离执行
dim 4 — run_bash 启用 / 禁用 toggle
dim 5 — Runtime __aenter__ 注入设置到全局单例
dim 6 — tools_override 不附加 task 工具
dim 7 — (在 test_toolkit.py 中) curl pipe deny
"""
from __future__ import annotations

import asyncio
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
    # 最后三段: bash, -c, "&& py_setup; echo hi"
    assert cmd[-2] == "-c"
    assert cmd[-1].endswith("echo hi")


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


# ── dim 5: Runtime 注入设置 ─────────────────────────────

def test_runtime_injects_settings(tmp_path: Path) -> None:
    from runtime import Runtime
    from runtime.core.mock_llm import MockLLMClient
    from runtime.settings import settings as _g

    ws = tmp_path / "ws"
    ws.mkdir()
    custom = _g.evolve(workspace=ws)
    saved = str(_g.workspace)

    async def run():
        async with Runtime(llm=MockLLMClient(responses=["ok"]), tools=[], settings=custom):
            assert str(_g.workspace) == str(ws), "注入失败"
        assert str(_g.workspace) == saved, "恢复失败"

    asyncio.run(run())


# ── dim 6: tools_override 不附加 task ───────────────────

def test_tools_override_no_task() -> None:
    from runtime.factory import build_runtime
    from runtime.tools.builtin import run_bash
    from runtime.core.mock_llm import MockLLMClient

    # tools_override 只有 run_bash
    agent = build_runtime(llm_override=MockLLMClient(responses=["ok"]), tools_override=[run_bash])
    names = [t.name for t in agent.tools]
    assert names == ["run_bash"], f"应只有 run_bash: {names}"

    # 不传 tools_override 时有全部默认工具
    agent2 = build_runtime(llm_override=MockLLMClient(responses=["ok"]))
    names2 = [t.name for t in agent2.tools]
    assert "task" in names2, f"默认应有 task: {names2}"
    assert "run_bash" in names2


# ── dim 8: pip install --user + import ─────────────────────

def test_sandbox_pip_user_install(tmp_path: Path) -> None:
    from runtime.settings import settings as _orig
    ev = _orig.evolve(workspace=tmp_path / "ws")
    import runtime.sandbox as sb
    import runtime.tools.builtin.code_exec as ce
    sb.settings = ev; ce.settings = ev
    try:
        r = sb.run_in_sandbox(
            "pip install --user colorama 2>&1 | tail -3; "
            "python3 -c 'import colorama; print(\"import OK\")'"
        )
        assert "import OK" in r.stdout, f"pip install --user 后 import 失败:\n{r.stdout}\n{r.stderr}"
    finally:
        sb.settings = _orig; ce.settings = _orig
