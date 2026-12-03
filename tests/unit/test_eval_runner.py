"""任务集执行与报告：用注入执行器做离线测试，不调用 LLM。"""
from __future__ import annotations

import itertools

from runtime.eval.runner import check_oracles, run_taskset
from runtime.eval.taskset import Task, parse_taskset

_counter = itertools.count(1)


def _llm(content: str = "done", tokens: int = 100) -> dict:
    return {"type": "llm_response", "thread_id": "main", "content": content,
            "tool_calls": [], "usage": {"total_tokens": tokens}}


def _tool(content: str = "ok", success: bool = True) -> dict:
    return {"type": "tool_result", "thread_id": "main", "content": content,
            "tool": "run_bash", "success": success}


def _turn(ms: float = 10.0) -> dict:
    return {"type": "turn_done", "thread_id": "main", "total_duration_ms": ms}


def _taskset() -> object:
    return parse_taskset({
        "name": "mini",
        "tasks": [
            {"name": "ok", "prompt": "p", "max_steps": 5,
             "assertions": [{"type": "file_exists", "path": "out.txt"}]},
            {"name": "bad", "prompt": "p", "max_steps": 5,
             "assertions": [{"type": "file_contains", "path": "out.txt", "text": "expected"}]},
        ],
    })


def _executor(writes=None, events=None):
    writes = writes or {}

    def execute(task: Task, workspace, max_steps: int):
        if task.name in writes:
            (workspace / "out.txt").write_text(writes[task.name])
        return f"run-{task.name}-{next(_counter)}", events or [_llm(), _turn()]

    return execute


def test_pass_and_fail_report(tmp_path):
    report = run_taskset(
        _taskset(), work_root=tmp_path,
        execute=_executor(writes={"ok": "anything", "bad": "wrong"}),
    )
    assert report.total_runs == 2
    assert report.total_passes == 1
    assert report.pass_rate == 0.5
    markdown = report.to_markdown()
    assert "| ok | 1/1 |" in markdown
    assert "| bad | 0/1 |" in markdown
    assert "planning" in markdown
    assert "run-ok-" in markdown and "run-bad-" in markdown


def test_repeats_and_pass_at_k(tmp_path):
    written = {"ok": "anything", "bad": "expected"}
    report = run_taskset(
        _taskset(), repeats=2, work_root=tmp_path,
        execute=_executor(writes=written),
    )
    assert report.tasks[0].repeats == 2
    assert report.tasks[0].passes == 2
    assert report.tasks[0].pass_at_k
    assert report.tasks[1].passes == 2


def test_execution_failure_when_budget_exhausted(tmp_path):
    events = [{"type": "llm_response", "thread_id": "main", "content": "",
               "tool_calls": [{"name": "run_bash", "args": {}}],
               "usage": {"total_tokens": 10}} for _ in range(3)]
    report = run_taskset(
        _taskset(), max_steps=3, task_names=["bad"], work_root=tmp_path,
        execute=_executor(events=events),
    )
    outcome = report.tasks[0].outcomes[0]
    assert not outcome.passed
    assert outcome.failure.kind == "execution"


def test_network_failure_classified_first(tmp_path):
    events = [_tool("Error: Connection refused"), _llm(), _turn()]
    report = run_taskset(
        _taskset(), task_names=["bad"], work_root=tmp_path,
        execute=_executor(events=events),
    )
    assert report.tasks[0].outcomes[0].failure.kind == "network"


def test_filter_unknown_task_raises(tmp_path):
    try:
        run_taskset(_taskset(), work_root=tmp_path, task_names=["nope"],
                    execute=_executor())
    except ValueError as exc:
        assert "未知任务" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_check_oracles(tmp_path):
    taskset = parse_taskset({
        "name": "o",
        "tasks": [{
            "name": "t", "prompt": "p",
            "oracle": ["printf x > out.txt"],
            "assertions": [{"type": "file_exists", "path": "out.txt"}],
        }],
    })
    rows = check_oracles(taskset, work_root=tmp_path)
    assert rows == [("t", True, "全部断言通过")]