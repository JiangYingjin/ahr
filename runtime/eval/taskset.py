"""任务集格式：一个任务 = prompt + 可执行断言。

设计目标（roadmap v0.1）：
- 判定不依赖「模型自己说完成了」，而是对工作区做可执行检查；
- 任务集用 TOML（标准库 tomllib）或 JSON，零外部依赖；
- 支持 setup（预置文件）与 oracle（参考解，用于确认任务可解）。

TOML 示例::

    name = "l0-dev"
    split = "dev"

    [[tasks]]
    name = "write-hello"
    prompt = "在工作区创建 hello.txt，内容为 hello ahr。"
    max_steps = 8

    [[tasks.setup]]
    path = "seed.txt"
    content = "seed"

    [[tasks.assertions]]
    type = "file_exists"
    path = "hello.txt"

    [[tasks.assertions]]
    type = "file_contains"
    path = "hello.txt"
    text = "hello"
"""
from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ASSERTION_TYPES: tuple[str, ...] = (
    "file_exists",
    "file_missing",
    "file_contains",
    "file_equals",
    "exit_code",
    "llm_judge",
)


class TasksetError(ValueError):
    """任务集格式错误（给用户看的错误，不是内部异常）。"""


@dataclass(frozen=True)
class Assertion:
    """单条可执行断言。除 llm_judge 外全部离线、确定性。"""

    type: str
    path: str = ""
    text: str = ""
    command: str = ""
    equals: int = 0
    criteria: str = ""


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    max_steps: int = 12
    repeats: int = 1
    setup: tuple[tuple[str, str], ...] = ()
    oracle: tuple[str, ...] = ()
    assertions: tuple[Assertion, ...] = ()


@dataclass(frozen=True)
class Taskset:
    name: str
    tasks: tuple[Task, ...]
    description: str = ""
    split: str = "dev"          # dev | holdout
    source: str = ""

    def task(self, name: str) -> Task:
        for t in self.tasks:
            if t.name == name:
                return t
        raise KeyError(name)


def load_taskset(path: str | Path) -> Taskset:
    """按扩展名读取 .toml / .json 任务集。"""
    p = Path(path)
    if not p.exists():
        raise TasksetError(f"taskset not found: {p}")
    raw = p.read_text(encoding="utf-8")
    try:
        data: dict[str, Any] = tomllib.loads(raw) if p.suffix == ".toml" else json.loads(raw)
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise TasksetError(f"cannot parse {p}: {exc}") from exc
    return parse_taskset(data, source=str(p))


def parse_taskset(data: dict[str, Any], source: str = "") -> Taskset:
    """从已解析的 dict 构造 Taskset，并做严格校验。"""
    name = str(data.get("name", "")).strip()
    if not name:
        raise TasksetError("taskset 缺少 name")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise TasksetError(f"taskset '{name}' 没有 tasks")

    split = str(data.get("split", "dev")).strip() or "dev"
    if split not in ("dev", "holdout"):
        raise TasksetError(f"非法 split: {split}（只允许 dev / holdout）")

    tasks = tuple(_parse_task(item, f"{name}[{i}]") for i, item in enumerate(raw_tasks))
    seen: set[str] = set()
    for t in tasks:
        if t.name in seen:
            raise TasksetError(f"任务名重复: {t.name}")
        seen.add(t.name)
    return Taskset(
        name=name,
        tasks=tasks,
        description=str(data.get("description", "")),
        split=split,
        source=source,
    )


def _parse_task(item: Any, where: str) -> Task:
    if not isinstance(item, dict):
        raise TasksetError(f"{where} 必须是对象")
    name = str(item.get("name", "")).strip()
    prompt = str(item.get("prompt", "")).strip()
    if not name or not prompt:
        raise TasksetError(f"{where} 缺少 name 或 prompt")
    max_steps = int(item.get("max_steps", 12))
    repeats = int(item.get("repeats", 1))
    if max_steps < 1:
        raise TasksetError(f"{where}.max_steps 必须 >= 1")
    if repeats < 1:
        raise TasksetError(f"{where}.repeats 必须 >= 1")

    setup = tuple(_parse_setup(s, f"{where}.setup[{i}]") for i, s in enumerate(item.get("setup", [])))
    assertions = tuple(
        _parse_assertion(a, f"{where}.assertions[{i}]")
        for i, a in enumerate(item.get("assertions", []))
    )
    if not assertions:
        raise TasksetError(f"{where} 至少需要一条 assertion（否则无法判定成功）")
    oracle = _parse_oracle(item.get("oracle", []))
    return Task(
        name=name,
        prompt=prompt,
        max_steps=max_steps,
        repeats=repeats,
        setup=setup,
        oracle=oracle,
        assertions=assertions,
    )


def _parse_oracle(raw: Any) -> tuple[str, ...]:
    """兼容两种写法：字符串数组，或 ``[[tasks.oracle]] command = ...``。"""
    if not isinstance(raw, list):
        raise TasksetError("oracle 必须是数组")
    commands: list[str] = []
    for item in raw:
        text = str(item.get("command", "")).strip() if isinstance(item, dict) else str(item).strip()
        if text:
            commands.append(text)
    return tuple(commands)


def _parse_setup(item: Any, where: str) -> tuple[str, str]:
    if not isinstance(item, dict) or "path" not in item:
        raise TasksetError(f"{where} 需要 path")
    return str(item["path"]), str(item.get("content", ""))


def _parse_assertion(item: Any, where: str) -> Assertion:
    if not isinstance(item, dict):
        raise TasksetError(f"{where} 必须是对象")
    kind = str(item.get("type", "")).strip()
    if kind not in ASSERTION_TYPES:
        raise TasksetError(f"{where}.type 非法: {kind}（可用: {', '.join(ASSERTION_TYPES)}）")
    assertion = Assertion(
        type=kind,
        path=str(item.get("path", "")),
        text=str(item.get("text", "")),
        command=str(item.get("command", "")),
        equals=int(item.get("equals", 0)),
        criteria=str(item.get("criteria", "")),
    )
    if kind in ("file_exists", "file_missing", "file_contains", "file_equals") and not assertion.path:
        raise TasksetError(f"{where} 缺少 path")
    if kind in ("file_contains", "file_equals") and not assertion.text:
        raise TasksetError(f"{where} 缺少 text")
    if kind == "exit_code" and not assertion.command:
        raise TasksetError(f"{where} 缺少 command")
    if kind == "llm_judge" and not assertion.criteria:
        raise TasksetError(f"{where} 缺少 criteria")
    return assertion