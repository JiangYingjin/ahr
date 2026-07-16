"""edit_file tool: exact string replace, uniqueness check, path handling."""

import asyncio
import pytest
from runtime.core.executor import ToolExecutor, ToolCall
from runtime.tools.builtin.file_ops import edit_file


def test_edit_success(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("first line\nsecond line\nthird line")
    executor = ToolExecutor([edit_file])
    r = asyncio.run(executor.aexecute(ToolCall(name="edit_file", args={
        "path": str(f), "old_string": "second line", "new_string": "replaced"
    }, id="e1")))
    assert "Replaced 1 occurrence" in r
    assert f.read_text() == "first line\nreplaced\nthird line"


def test_edit_not_found(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello world")
    executor = ToolExecutor([edit_file])
    r = asyncio.run(executor.aexecute(ToolCall(name="edit_file", args={
        "path": str(f), "old_string": "nope", "new_string": "x"
    }, id="e2")))
    assert "not found" in r.lower()


def test_edit_not_unique(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello\nhello\nworld")
    executor = ToolExecutor([edit_file])
    r = asyncio.run(executor.aexecute(ToolCall(name="edit_file", args={
        "path": str(f), "old_string": "hello", "new_string": "hi"
    }, id="e3")))
    assert "unique" in r.lower()


def test_edit_file_not_exist(tmp_path):
    executor = ToolExecutor([edit_file])
    r = asyncio.run(executor.aexecute(ToolCall(name="edit_file", args={
        "path": "/nonexistent/path.txt", "old_string": "x", "new_string": "y"
    }, id="e4")))
    assert "not found" in r.lower()


def test_edit_empty_old_string(tmp_path):
    f = tmp_path / "dummy.txt"
    f.write_text("some content")
    executor = ToolExecutor([edit_file])
    r = asyncio.run(executor.aexecute(ToolCall(name="edit_file", args={
        "path": str(f), "old_string": "", "new_string": "y"
    }, id="e5")))
    assert "must not be empty" in r
