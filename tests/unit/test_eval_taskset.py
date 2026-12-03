"""任务集格式：TOML/JSON 解析与校验。"""
from __future__ import annotations

import json

import pytest

from runtime.eval.taskset import TasksetError, load_taskset, parse_taskset

TOML = """
name = "mini"
split = "holdout"

[[tasks]]
name = "one"
prompt = "写一个文件"
max_steps = 5

[[tasks.setup]]
path = "seed.txt"
content = "seed"

[[tasks.assertions]]
type = "file_exists"
path = "out.txt"

[[tasks.oracle]]
command = "printf ok > out.txt"
"""


def test_load_toml(tmp_path):
    path = tmp_path / "set.toml"
    path.write_text(TOML, encoding="utf-8")
    ts = load_taskset(path)
    assert ts.name == "mini"
    assert ts.split == "holdout"
    assert ts.tasks[0].setup == (("seed.txt", "seed"),)
    assert ts.tasks[0].oracle == ("printf ok > out.txt",)
    assert ts.tasks[0].assertions[0].type == "file_exists"


def test_load_json(tmp_path):
    data = {
        "name": "j",
        "tasks": [{
            "name": "t",
            "prompt": "p",
            "assertions": [{"type": "exit_code", "command": "true"}],
            "oracle": ["true"],
        }],
    }
    path = tmp_path / "set.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    ts = load_taskset(path)
    assert ts.tasks[0].assertions[0].equals == 0


def test_duplicate_names_rejected():
    with pytest.raises(TasksetError, match="重复"):
        parse_taskset({
            "name": "dup",
            "tasks": [
                {"name": "a", "prompt": "p", "assertions": [{"type": "file_exists", "path": "x"}]},
                {"name": "a", "prompt": "p", "assertions": [{"type": "file_exists", "path": "x"}]},
            ],
        })


def test_unknown_assertion_rejected():
    with pytest.raises(TasksetError, match="type 非法"):
        parse_taskset({
            "name": "bad",
            "tasks": [{"name": "a", "prompt": "p", "assertions": [{"type": "magic"}]}],
        })


def test_task_requires_assertion():
    with pytest.raises(TasksetError, match="至少需要一条 assertion"):
        parse_taskset({"name": "bad", "tasks": [{"name": "a", "prompt": "p"}]})


def test_invalid_split():
    with pytest.raises(TasksetError, match="split"):
        parse_taskset({"name": "x", "split": "test", "tasks": [
            {"name": "a", "prompt": "p", "assertions": [{"type": "file_exists", "path": "x"}]}]})


def test_assertion_requires_fields():
    with pytest.raises(TasksetError, match="缺少 text"):
        parse_taskset({"name": "x", "tasks": [
            {"name": "a", "prompt": "p", "assertions": [{"type": "file_contains", "path": "x"}]}]})


def test_missing_file():
    with pytest.raises(TasksetError, match="not found"):
        load_taskset("/nonexistent/taskset.toml")