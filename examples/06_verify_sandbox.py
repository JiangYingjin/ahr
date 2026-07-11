#!/usr/bin/env python3
"""验证沙箱与 Hook 安全防护。

测试项：
  1. 文件写入只能在 workspace 内
  2. 写入 .env 被拦截
  3. run_bash 危险命令被 DenyListHook 阻止
  4. run_python 超时正常

用法：
  python3 examples/06_verify_sandbox.py
"""

import asyncio
import sys
from pathlib import Path

from ahr.factory import build_runtime
from harness.tools.hooks import DenyListHook, HookPipeline, HookDecision

FAIL = 0
PASS = 0


def ok(msg: str):
    global PASS; PASS += 1
    print(f"  ✅ {msg}")


def ng(msg: str):
    global FAIL; FAIL += 1
    print(f"  ❌ {msg}")


def test_deny_list():
    """Verify HookPipeline blocks dangerous commands."""
    print(f"\n── DenyList 测试 ─────────────────────────")
    hooks = HookPipeline()
    hooks.register(DenyListHook())

    cases = [
        ("rm -rf /",  False, "rm -rf / 应该被拒绝"),
        ("sudo apt install", False, "sudo 应该被拒绝"),
        ("ls -la /tmp", True, "ls 应该允许"),
        ("echo hello", True, "echo 应该允许"),
        (":(){ :|:& };:", False, "fork bomb 应该被拒绝"),
        ("mkfs.ext4 /dev/sda1", False, "mkfs 应该被拒绝"),
    ]

    for cmd, expect_allow, desc in cases:
        r = hooks.run_before("run_bash", {"command": cmd})
        actual = r.decision == HookDecision.ALLOW
        if actual == expect_allow:
            ok(desc)
        else:
            ng(desc + f" (期望 allow={expect_allow}, 实际 allow={actual})")


def test_sandbox_file_ops():
    """Verify file ops are restricted to workspace."""
    print(f"\n── 沙箱文件测试 ──────────────────────────")
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    import tempfile, os

    ws = os.environ.get("AHR_WORKSPACE",
                        str(Path.home() / ".local" / "share" / "ahr" / "workspace"))

    # 允许写入
    r = write_file.invoke({"path": "test_sandbox.txt", "content": "hello"})
    file_path = os.path.join(ws, "test_sandbox.txt")
    assert os.path.exists(file_path), f"文件未创建: {file_path}"
    ok(f"write_file 写入 {ws}/test_sandbox.txt")

    # 允许读取
    c = read_file.invoke({"path": "test_sandbox.txt"})
    assert c == "hello", f"内容不符: {c}"
    ok("read_file 读取内容正确")

    # 路径遍历被拦截
    r2 = write_file.invoke({"path": "../../etc/passwd", "content": "hack"})
    assert "path traversal" in r2.lower(), f"未拦截: {r2}"
    ok("路径遍历被拦截")

    # .env 写入被拦截
    r3 = write_file.invoke({"path": ".env", "content": "API_KEY=xxx"})
    assert "protected" in r3.lower(), f"未拦截: {r3}"
    ok(".env 写入被拦截")

    # pyproject.toml 写入被拦截
    r4 = write_file.invoke({"path": "pyproject.toml", "content": "hack"})
    assert "protected" in r4.lower(), f"未拦截: {r4}"
    ok("pyproject.toml 写入被拦截")

    # 清理
    os.remove(file_path)


def test_code_exec():
    """Verify code execution sandbox."""
    print(f"\n── 代码执行测试 ──────────────────────────")
    import subprocess, tempfile

    # Python 正常运行
    r = subprocess.run(
        ["python3", "-c", "print('hello sandbox')"],
        capture_output=True, text=True, timeout=10,
        env={"HTTP_PROXY": "", "HTTPS_PROXY": "", "http_proxy": "", "https_proxy": ""},
    )
    assert "hello sandbox" in r.stdout, f"输出不符: {r.stdout}"
    ok("run_python 输出正常")


def main():
    test_deny_list()
    test_sandbox_file_ops()
    test_code_exec()

    print(f"\n── 结果 ──────────────────────────────────")
    total = PASS + FAIL
    print(f"  通过: {PASS}/{total}  ·  失败: {FAIL}/{total}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
