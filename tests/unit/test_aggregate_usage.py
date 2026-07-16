"""aggregate_usage — pure function unit test (no AgentRuntime)."""


def test_duration_from_first_last_ts():
    from runtime.events.store import aggregate_usage
    import json
    import tempfile
    from pathlib import Path

    events = [
        {"type": "session_init", "ts": "2026-07-14T10:00:00.000+08:00"},
        {"type": "llm_response", "ts": "2026-07-14T10:00:00.100+08:00",
         "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
        {"type": "tool_result", "ts": "2026-07-14T10:00:00.250+08:00"},
        {"type": "turn_done", "ts": "2026-07-14T10:00:01.500+08:00"},
    ]
    fp = Path(tempfile.mktemp(suffix=".jsonl"))
    fp.write_text("\n".join(json.dumps(e) for e in events))
    result = aggregate_usage(fp)
    fp.unlink()

    assert result["total_duration_ms"] == 1500.0
    assert result["prompt_tokens"] == 5
    assert result["completion_tokens"] == 3
    assert result["steps"] == 1
    assert result["turns"] == 1
    assert result["tool_calls"] == 1
