"""任务级评测：任务集 → 隔离执行 → 断言判定 → 可溯源报告。"""

from runtime.eval.assertions import AssertionResult, evaluate, oracle_check, task_passed
from runtime.eval.runner import (
    EvalReport,
    TaskEval,
    check_oracles,
    execute_task,
    prepare_workspace,
    run_taskset,
)
from runtime.eval.scorer import (
    FAILURE_KINDS,
    FailureInfo,
    TaskOutcome,
    classify_failure,
    score_task_run,
)
from runtime.eval.taskset import (
    ASSERTION_TYPES,
    Assertion,
    Task,
    Taskset,
    TasksetError,
    load_taskset,
    parse_taskset,
)

__all__ = [
    "ASSERTION_TYPES",
    "Assertion",
    "AssertionResult",
    "EvalReport",
    "FAILURE_KINDS",
    "FailureInfo",
    "Task",
    "TaskEval",
    "TaskOutcome",
    "Taskset",
    "TasksetError",
    "check_oracles",
    "classify_failure",
    "evaluate",
    "execute_task",
    "load_taskset",
    "oracle_check",
    "parse_taskset",
    "prepare_workspace",
    "run_taskset",
    "score_task_run",
    "task_passed",
]