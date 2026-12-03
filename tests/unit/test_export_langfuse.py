"""Tests for runtime.export.langfuse — ingestion 批次构造与 dry-run。"""

import json

from runtime.export.langfuse import build_batch, export_run


def _events():
    return [
        {"type": "session_init", "thread_id": "main", "seq": 1, "ts": "2026-12-03T10:00:00+08:00",
         "system_prompt": "sys", "tools": ["run_bash"], "model": "main"},
        {"type": "user_message", "thread_id": "main", "seq": 2, "ts": "2026-12-03T10:00:01+08:00",
         "content": "写个文件"},
        {"type": "llm_response", "thread_id": "main", "seq": 3, "ts": "2026-12-03T10:00:02+08:00",
         "content": "好的", "tool_calls": [{"name": "write_file", "args": {}, "id": "c1"}],
         "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
         "model": "main"},
        {"type": "tool_result", "thread_id": "main", "seq": 4, "ts": "2026-12-03T10:00:03+08:00",
         "tool": "write_file", "success": True, "content": "ok"},
        {"type": "turn_done", "thread_id": "main", "seq": 5, "ts": "2026-12-03T10:00:04+08:00",
         "last_output": "完成"},
    ]


class TestBuildBatch:
    def test_types_and_fields(self):
        batch = build_batch(_events(), run_id="run-x")
        types = [b["type"] for b in batch]
        assert types.count("trace-create") == 1
        assert types.count("generation-create") == 1
        assert types.count("span-create") == 1

        trace = next(b for b in batch if b["type"] == "trace-create")["body"]
        assert trace["name"] == "run-x"
        assert trace["input"] == "写个文件"
        assert trace["output"] == "完成"

        gen = next(b for b in batch if b["type"] == "generation-create")["body"]
        assert gen["model"] == "main"
        assert gen["usage"] == {"input": 100, "output": 20, "total": 120}

        span = next(b for b in batch if b["type"] == "span-create")["body"]
        assert span["name"] == "tool:write_file"
        assert span["level"] == "DEFAULT"

    def test_empty_events(self):
        assert build_batch([], run_id="r") == []

    def test_tool_error_span_level(self):
        events = [
            {"type": "user_message", "thread_id": "main", "seq": 1, "ts": "t1", "content": "x"},
            {"type": "tool_result", "thread_id": "main", "seq": 2, "ts": "t2",
             "tool": "run_bash", "success": False, "content": "err"},
        ]
        batch = build_batch(events)
        span = next(b for b in batch if b["type"] == "span-create")["body"]
        assert span["level"] == "ERROR"


class TestExportRun:
    def test_dry_run_no_network(self, tmp_path):
        run_dir = tmp_path / "run-demo"
        run_dir.mkdir()
        path = run_dir / "events.jsonl"
        path.write_text("\n".join(json.dumps(e) for e in _events()), encoding="utf-8")

        result = export_run(path, dry_run=True)
        assert result["run_id"] == "run-demo"
        assert result["items"] == 3
        assert result["sent"] is False
        assert result["types"] == {"trace-create": 1, "generation-create": 1, "span-create": 1}
        assert len(result["sample"]) == 3

    def test_send_requires_credentials(self, tmp_path):
        run_dir = tmp_path / "run-demo"
        run_dir.mkdir()
        path = run_dir / "events.jsonl"
        path.write_text("\n".join(json.dumps(e) for e in _events()), encoding="utf-8")
        try:
            export_run(path, dry_run=False)
        except ValueError as exc:
            assert "host/public_key/secret_key" in str(exc)
        else:
            raise AssertionError("expected ValueError")