"""任务集执行与报告：每次采样独立工作区，报告里每个数字都能追到 run_id。

库消费者可直接调用 ``run_taskset``，并注入 ``execute`` 做离线测试；
CLI 默认执行器会构建真实 runtime 并调用 LLM。
"""
from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from runtime.eval.assertions import evaluate, task_passed
from runtime.eval.scorer import TaskOutcome, score_task_run
from runtime.eval.taskset import Assertion, Task, Taskset
from runtime.events.recorder import load_events
from runtime.settings import settings

# 执行器契约：(task, workspace, max_steps) -> (run_id, events)
Executor = Callable[[Task, Path, int], tuple[str, list[dict]]]
Judge = Callable[[Assertion, Path], tuple[bool, str]]


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


@dataclass
class TaskEval:
    task: Task
    outcomes: list[TaskOutcome]

    @property
    def repeats(self) -> int:
        return len(self.outcomes)

    @property
    def passes(self) -> int:
        return sum(1 for o in self.outcomes if o.passed)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.repeats if self.repeats else 0.0

    @property
    def pass_at_k(self) -> bool:
        """pass^k 语义：全部采样都通过才算稳定通过。"""
        return self.repeats > 0 and self.passes == self.repeats

    def median_metric(self, name: str) -> float:
        return median([float(getattr(o.score, name)) for o in self.outcomes])

    def dominant_failure(self) -> str:
        kinds = [o.failure.kind for o in self.outcomes if o.failure]
        if not kinds:
            return "-"
        return max(set(kinds), key=kinds.count)

    def to_dict(self) -> dict:
        return {
            "task": self.task.name,
            "repeats": self.repeats,
            "passes": self.passes,
            "pass_rate": round(self.pass_rate, 3),
            "pass_at_k": self.pass_at_k,
            "median_steps": self.median_metric("steps"),
            "median_tokens": self.median_metric("tokens"),
            "median_tool_calls": self.median_metric("tool_calls"),
            "dominant_failure": self.dominant_failure(),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass
class EvalReport:
    taskset: Taskset
    model: str
    started_at: str
    tasks: list[TaskEval] = field(default_factory=list)

    @property
    def total_runs(self) -> int:
        return sum(t.repeats for t in self.tasks)

    @property
    def total_passes(self) -> int:
        return sum(t.passes for t in self.tasks)

    @property
    def pass_rate(self) -> float:
        return self.total_passes / self.total_runs if self.total_runs else 0.0

    @property
    def stable_tasks(self) -> int:
        return sum(1 for t in self.tasks if t.pass_at_k)

    def to_dict(self) -> dict:
        return {
            "taskset": self.taskset.name,
            "split": self.taskset.split,
            "model": self.model,
            "started_at": self.started_at,
            "tasks": [t.to_dict() for t in self.tasks],
            "totals": {
                "runs": self.total_runs,
                "passes": self.total_passes,
                "pass_rate": round(self.pass_rate, 3),
                "stable_tasks": self.stable_tasks,
                "tasks": len(self.tasks),
            },
        }

    def to_markdown(self) -> str:
        lines: list[str] = [
            f"# AHR Eval — {self.taskset.name}",
            "",
            f"- split: `{self.taskset.split}`",
            f"- model: `{self.model}`",
            f"- started: {self.started_at}",
            f"- task pass rate: **{self.total_passes}/{self.total_runs}** ({self.pass_rate:.0%})",
            f"- stable tasks (pass^k): **{self.stable_tasks}/{len(self.tasks)}**",
            "",
            "| task | pass | steps(med) | tokens(med) | failure |",
            "|------|------|-----------|-------------|---------|",
        ]
        for t in self.tasks:
            lines.append(
                f"| {t.task.name} | {t.passes}/{t.repeats} | "
                f"{t.median_metric('steps'):.0f} | {t.median_metric('tokens'):.0f} | "
                f"{t.dominant_failure()} |"
            )
        failures = [(t, o) for t in self.tasks for o in t.outcomes if not o.passed]
        if failures:
            lines += ["", "## 失败详情", ""]
            for t, o in failures:
                assert_failed = [r for r in o.assertion_results if not r.ok]
                lines.append(f"### {t.task.name} — run `{o.run_id}`")
                lines.append("")
                for r in assert_failed:
                    target = r.assertion.path or r.assertion.command
                    lines.append(f"- `{r.assertion.type}` {target}: {r.detail}")
                if o.failure:
                    lines.append(f"- failure class: **{o.failure.kind}** — {o.failure.detail}")
                lines.append("")
        lines += [
            "",
            "## Runs（数字溯源）",
            "",
            "| task | repeat | run_id | passed | steps | tokens |",
            "|------|--------|--------|--------|-------|--------|",
        ]
        for t in self.tasks:
            for i, o in enumerate(t.outcomes, 1):
                lines.append(
                    f"| {t.task.name} | {i} | `{o.run_id}` | "
                    f"{'✓' if o.passed else '✗'} | {o.score.steps} | {o.score.tokens} |"
                )
        return "\n".join(lines) + "\n"


def prepare_workspace(root: Path, task: Task) -> Path:
    """每次采样独立工作区：清空后写入 setup 文件。"""
    workspace = root / task.name / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    for rel, content in task.setup:
        target = (workspace / rel).resolve()
        if workspace.resolve() not in target.parents:
            raise ValueError(f"setup 路径越界: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return workspace


def execute_task(task: Task, workspace: Path, max_steps: int) -> tuple[str, list[dict]]:
    """默认执行器：在隔离工作区里跑真实 runtime，返回 (run_id, events)。"""
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session

    old_workspace = settings.workspace
    settings.workspace = workspace
    try:
        runtime = build_runtime(mode="yolo")
        run_id = f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{task.name}"
        asyncio.run(run_session(
            runtime, task.prompt, run_id=run_id,
            verbose=False, log_file=False, max_steps=max_steps,
        ))
    finally:
        settings.workspace = old_workspace
    events_path = settings.log_dir / run_id / "events.jsonl"
    return run_id, load_events(str(events_path))


def run_taskset(
    taskset: Taskset,
    repeats: int | None = None,
    max_steps: int | None = None,
    execute: Executor | None = None,
    judge: Judge | None = None,
    work_root: Path | None = None,
    task_names: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> EvalReport:
    """执行整个任务集，返回可渲染的报告。

    ``repeats`` 覆盖任务自带值；``max_steps`` 同理，用于统一预算对照。
    ``task_names`` 用于只跑子集（调试），正式报告应跑全量。
    """
    execute = execute or execute_task
    selected = [t for t in taskset.tasks if not task_names or t.name in task_names]
    if task_names:
        missing = set(task_names) - {t.name for t in selected}
        if missing:
            raise ValueError(f"未知任务: {', '.join(sorted(missing))}")
    root = work_root or (settings.ahr_dir / "eval" / "workspaces")
    report = EvalReport(
        taskset=taskset,
        model=settings.model_name or "unknown",
        started_at=datetime.now().astimezone().isoformat(),
    )
    for task in selected:
        n = repeats or task.repeats
        budget = max_steps or task.max_steps
        outcomes: list[TaskOutcome] = []
        for i in range(n):
            workspace = prepare_workspace(root / taskset.name / f"r{i + 1}", task)
            if progress:
                progress(f"[{task.name}] repeat {i + 1}/{n} ...")
            run_id, events = execute(task, workspace, budget)
            assertion_results = evaluate(task.assertions, workspace, judge=judge)
            score, passed, failure = score_task_run(events, assertion_results, budget)
            outcomes.append(TaskOutcome(
                run_id=run_id, score=score, passed=passed,
                assertion_results=assertion_results, failure=failure,
            ))
        report.tasks.append(TaskEval(task=task, outcomes=outcomes))
    return report


def check_oracles(taskset: Taskset, work_root: Path | None = None) -> list[tuple[str, bool, str]]:
    """离线确认每个任务的参考解都能通过断言（防止任务本身不可解）。"""
    from runtime.eval.assertions import oracle_check

    root = work_root or (settings.ahr_dir / "eval" / "oracle")
    results: list[tuple[str, bool, str]] = []
    for task in taskset.tasks:
        workspace = root / taskset.name / task.name
        if workspace.exists():
            shutil.rmtree(workspace)
        checks = oracle_check(task, workspace)
        ok = task_passed(checks)
        detail = "; ".join(f"{c.assertion.type}: {c.detail}" for c in checks if not c.ok) or "全部断言通过"
        results.append((task.name, ok, detail))
    return results