"""Stop/resume: resume seq continuity + no auto-replay — unique behaviors."""

import asyncio
import json

from tests.framework import load_events_from
from tests.framework import assert_seq_monotonic


class TestStopResumeIntegration:
    def test_resume_keeps_seq_contiguous(self, runner, tmp_path):
        from runtime.core.mock_llm import MockLLMClient
        from runtime.events.recorder import EventRecorder
        from runtime.events.runs import resume_session
        from runtime.events.store import run_dir as _run_dir
        from runtime.factory import build_runtime
        from runtime.settings import settings as _s

        orig, _s.log_dir = _s.log_dir, tmp_path
        try:
            run_dir = _run_dir("resume_seq"); run_dir.mkdir(parents=True)
            ep = run_dir / "events.jsonl"
            mock = MockLLMClient([{"content": "Step 1", "tool_calls": []}])
            rt = build_runtime(llm_override=mock)
            with EventRecorder(str(ep), flush_interval=1) as rec:
                rec.record_raw("session_init", {"system_prompt": "", "tools": [], "model": "mock"})
                rec.record_raw("user_message", {"content": "do"})
                asyncio.run(rt.recorded_invoke("do", rec, run_id="resume_seq"))
            mock2 = MockLLMClient([{"content": "Resumed", "tool_calls": []}])
            asyncio.run(resume_session(runner, "resume_seq", mock_llm=mock2))
            assert_seq_monotonic(load_events_from(ep), "main")
        finally:
            _s.log_dir = orig

    def test_resume_discards_pending(self, runner, tmp_path):
        from runtime.core.mock_llm import MockLLMClient
        from runtime.events.recorder import load_events
        from runtime.events.runs import resume_session
        from runtime.events.store import run_dir as _run_dir
        from runtime.settings import settings as _s

        orig, _s.log_dir = _s.log_dir, tmp_path
        try:
            run_dir = _run_dir("pending_reeval"); run_dir.mkdir(parents=True)
            ep = run_dir / "events.jsonl"
            events = [
                {"type": "session_init", "thread_id": "main", "seq": 1, "system_prompt": "", "tools": [], "model": "mock"},
                {"type": "user_message", "thread_id": "main", "seq": 2, "content": "write"},
                {"type": "llm_response", "thread_id": "main", "seq": 3, "content": "",
                 "tool_calls": [{"name": "write_file", "args": {"path": "/tmp/x.txt", "content": "hello"}, "id": "c1"}]},
            ]
            with open(ep, "w") as f:
                for e in events:
                    f.write(json.dumps(e) + "\n")
            (run_dir / "meta.json").write_text(json.dumps({"run_id": "x", "model": "mock"}))
            mock = MockLLMClient([{"content": "Re-evaluating", "tool_calls": []}])
            asyncio.run(resume_session(runner, "pending_reeval", mock_llm=mock))
            events2 = load_events(str(ep))
            replayed = [e for e in events2 if e.get("type") == "tool_result" and e.get("tool_call_id") == "c1"]
            assert len(replayed) == 0
        finally:
            _s.log_dir = orig
