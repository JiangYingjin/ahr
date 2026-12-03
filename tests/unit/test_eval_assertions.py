"""断言执行：文件/内容/退出码/越界/oracle。"""
from __future__ import annotations

from pathlib import Path

from runtime.eval.assertions import evaluate, oracle_check, task_passed
from runtime.eval.taskset import Assertion, Task


def _run(tmp_path: Path, assertion: Assertion):
    return evaluate([assertion], tmp_path)[0]


def test_file_exists(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    assert _run(tmp_path, Assertion("file_exists", path="a.txt")).ok
    assert not _run(tmp_path, Assertion("file_exists", path="b.txt")).ok


def test_file_missing(tmp_path):
    assert _run(tmp_path, Assertion("file_missing", path="a.txt")).ok
    (tmp_path / "a.txt").write_text("x")
    assert not _run(tmp_path, Assertion("file_missing", path="a.txt")).ok


def test_file_contains_and_equals(tmp_path):
    (tmp_path / "a.txt").write_text("hello ahr\n")
    assert _run(tmp_path, Assertion("file_contains", path="a.txt", text="ahr")).ok
    assert not _run(tmp_path, Assertion("file_contains", path="a.txt", text="nope")).ok
    assert _run(tmp_path, Assertion("file_equals", path="a.txt", text="hello ahr")).ok
    assert not _run(tmp_path, Assertion("file_equals", path="a.txt", text="hello")).ok


def test_exit_code(tmp_path):
    assert _run(tmp_path, Assertion("exit_code", command="test -d .")).ok
    bad = _run(tmp_path, Assertion("exit_code", command="exit 3", equals=3))
    assert bad.ok
    assert not _run(tmp_path, Assertion("exit_code", command="exit 3")).ok


def test_path_escape_rejected(tmp_path):
    result = _run(tmp_path, Assertion("file_exists", path="../outside.txt"))
    assert not result.ok
    assert "越界" in result.detail


def test_llm_judge_needs_judge(tmp_path):
    result = _run(tmp_path, Assertion("llm_judge", criteria="is fine"))
    assert not result.ok
    assert "llm_judge" in result.detail


def test_oracle_roundtrip(tmp_path):
    task = Task(
        name="t",
        prompt="p",
        setup=(("seed.txt", "seed"),),
        oracle=("printf ok > out.txt",),
        assertions=(Assertion("file_exists", path="out.txt"),),
    )
    results = oracle_check(task, tmp_path / "ws")
    assert task_passed(results)
    assert (tmp_path / "ws" / "seed.txt").read_text() == "seed"


def test_oracle_failure_reported(tmp_path):
    task = Task(
        name="t",
        prompt="p",
        oracle=("exit 9",),
        assertions=(Assertion("file_exists", path="out.txt"),),
    )
    results = oracle_check(task, tmp_path / "ws")
    assert not task_passed(results)
    assert "oracle" in results[0].detail