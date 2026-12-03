"""Tests for runtime.memory — Markdown 存储、L0/L1 注入与显式偏好提取。"""

from runtime.memory.extract import extract_from_events
from runtime.memory.store import (
    MemoryEntry, abstract, add_entry, get_entry, list_entries, memory_prompt,
    rebuild_index, remove_entry, write_overview,
)


def _entry(name: str, domain: str = "ahr") -> MemoryEntry:
    return MemoryEntry(name=name, description=f"desc-{name}", body=f"body-{name}", domain=domain)


class TestStore:
    def test_add_list_show_remove(self, tmp_path):
        add_entry(_entry("eval-swa"), base=tmp_path)
        add_entry(_entry("memory-l0"), base=tmp_path)

        entries = list_entries("ahr", base=tmp_path)
        assert [e.name for e in entries] == ["eval-swa", "memory-l0"]
        assert get_entry("eval-swa", "ahr", base=tmp_path).body == "body-eval-swa"

        assert remove_entry("eval-swa", "ahr", base=tmp_path) is True
        assert remove_entry("eval-swa", "ahr", base=tmp_path) is False
        assert [e.name for e in list_entries("ahr", base=tmp_path)] == ["memory-l0"]

    def test_index_rebuilt_with_entries(self, tmp_path):
        add_entry(_entry("a"), base=tmp_path)
        add_entry(_entry("b"), base=tmp_path)
        text = abstract("ahr", base=tmp_path)
        assert "Memory: ahr" in text
        assert "[a](entries/a.md)" in text
        assert "desc-b" in text

    def test_overview_and_memory_prompt(self, tmp_path):
        add_entry(_entry("a"), base=tmp_path)
        write_overview("项目背景：AHR 是手写 runtime", "ahr", base=tmp_path)

        assert "AHR 是手写 runtime" not in memory_prompt("ahr", "abstract", base=tmp_path)
        assert "AHR 是手写 runtime" in memory_prompt("ahr", "overview", base=tmp_path)
        assert memory_prompt("ahr", "off", base=tmp_path) == ""

    def test_rebuild_index_empty(self, tmp_path):
        path = rebuild_index("empty", base=tmp_path)
        assert "暂无记忆" in path.read_text(encoding="utf-8")


class TestExtract:
    def test_extracts_explicit_preference(self):
        events = [
            {"type": "user_message", "thread_id": "main", "content": "以后回答都用中文"},
            {"type": "user_message", "thread_id": "main", "content": "帮我查一下天气"},
            {"type": "user_message", "thread_id": "main", "content": "不要用 pkill 杀 Django"},
        ]
        entries = extract_from_events(events, run_id="run-1")
        assert len(entries) == 2
        assert all(e.source_run == "run-1" for e in entries)
        assert all(e.confidence == "high" for e in entries)

    def test_ignores_short_or_subagent_messages(self):
        events = [
            {"type": "user_message", "thread_id": "main", "content": "好"},
            {"type": "user_message", "thread_id": "sub", "content": "以后都用中文"},
        ]
        assert extract_from_events(events) == []