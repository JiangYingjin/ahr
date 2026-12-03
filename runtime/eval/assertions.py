"""断言的执行与结果：文件存在/内容/退出码/LLM judge。

除 llm_judge 外全部离线、确定性；路径必须落在任务工作区内。
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from runtime.eval.taskset import Assertion, Task

Judge = Callable[[Assertion, Path], tuple[bool, str]]


@dataclass(frozen=True)
class AssertionResult:
    assertion: Assertion
    ok: bool
    detail: str

    def to_dict(self) -> dict:
        return {
            "type": self.assertion.type,
            "path": self.assertion.path,
            "ok": self.ok,
            "detail": self.detail,
        }


def _resolve(workspace: Path, rel: str) -> Path:
    """把相对路径解析到工作区内；越界直接报错。"""
    root = workspace.resolve()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"路径越界: {rel}")
    return target


def evaluate(
    assertions: tuple[Assertion, ...] | list[Assertion],
    workspace: Path,
    judge: Judge | None = None,
) -> list[AssertionResult]:
    """逐条执行断言；单条断言异常只记失败，不中断整组。"""
    return [_run_one(a, workspace, judge) for a in assertions]


def task_passed(results: list[AssertionResult]) -> bool:
    return bool(results) and all(r.ok for r in results)


def _run_one(a: Assertion, workspace: Path, judge: Judge | None) -> AssertionResult:
    try:
        return _dispatch(a, workspace, judge)
    except Exception as exc:  # 断言本身出错也算失败，并保留原因
        return AssertionResult(a, False, f"断言执行异常: {exc}")


def _dispatch(a: Assertion, workspace: Path, judge: Judge | None) -> AssertionResult:
    if a.type == "file_exists":
        target = _resolve(workspace, a.path)
        if target.is_file():
            return AssertionResult(a, True, f"{a.path} 存在")
        return AssertionResult(a, False, f"{a.path} 不存在")
    if a.type == "file_missing":
        target = _resolve(workspace, a.path)
        if not target.exists():
            return AssertionResult(a, True, f"{a.path} 已不存在")
        return AssertionResult(a, False, f"{a.path} 仍然存在")
    if a.type in ("file_contains", "file_equals"):
        target = _resolve(workspace, a.path)
        if not target.is_file():
            return AssertionResult(a, False, f"{a.path} 不存在")
        content = target.read_text(encoding="utf-8", errors="replace")
        if a.type == "file_contains":
            ok = a.text in content
            return AssertionResult(a, ok, "内容匹配" if ok else f"未找到 {a.text!r}")
        ok = content.strip() == a.text.strip()
        return AssertionResult(a, ok, "内容一致" if ok else f"内容不一致: {content[:200]!r}")
    if a.type == "exit_code":
        proc = subprocess.run(
            ["bash", "-c", a.command],
            cwd=str(workspace), capture_output=True, text=True, timeout=60,
        )
        ok = proc.returncode == a.equals
        detail = f"exit={proc.returncode} expected={a.equals}"
        if not ok:
            err = (proc.stderr or proc.stdout or "").strip()[:400]
            detail += f" {err}" if err else ""
        return AssertionResult(a, ok, detail)
    if a.type == "llm_judge":
        if judge is None:
            return AssertionResult(a, False, "llm_judge 需要 --judge 才启用")
        ok, detail = judge(a, workspace)
        return AssertionResult(a, ok, detail)
    return AssertionResult(a, False, f"未知断言类型: {a.type}")


def oracle_check(task: Task, workspace: Path) -> list[AssertionResult]:
    """在干净工作区执行参考解，再跑断言，确认任务本身可解。"""
    workspace.mkdir(parents=True, exist_ok=True)
    for rel, content in task.setup:
        target = _resolve(workspace, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    for command in task.oracle:
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=str(workspace), capture_output=True, text=True, timeout=120,
        )
        if proc.returncode != 0:
            return [AssertionResult(
                Assertion(type="exit_code", command=command, equals=0),
                False,
                f"oracle 命令失败 exit={proc.returncode}: {(proc.stderr or proc.stdout)[:300]}",
            )]
    return evaluate(task.assertions, workspace)