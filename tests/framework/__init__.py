"""Event assertions + test helpers — pure functions, no I/O (unless stated)."""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from harness.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone


# ── Event assertions ──────────────────────────────────────

def assert_event_types(events: list[dict], required: set[str]):
    types = {e["type"] for e in events}
    missing = required - types
    if missing:
        raise AssertionError(f"[events] missing types: {missing}")


def assert_seq_monotonic(events: list[dict], thread_id: str = ""):
    by_tid: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        tid = e.get("thread_id", "main")
        if thread_id and tid != thread_id:
            continue
        by_tid[tid].append(e)
    for tid, es in sorted(by_tid.items()):
        seqs = [e["seq"] for e in es]
        if len(seqs) < 2:
            continue
        expected = list(range(1, len(seqs) + 1))
        if seqs != expected:
            raise AssertionError(
                f"[seq] {tid}: expected 1..{len(seqs)} contiguous, "
                f"got {seqs[:5]}... (len={len(seqs)})"
            )


def assert_no_orphan_tool_results(events: list[dict]):
    call_ids = {tc.get("id") for e in events if e.get("type") == "llm_response" for tc in e.get("tool_calls", [])}
    orphans = [e for e in events if e.get("type") == "tool_result" and e.get("tool_call_id") not in call_ids]
    if orphans:
        raise AssertionError(f"[events] {len(orphans)} tool_result(s) without matching tool_call: "
                             f"{[e.get('tool_call_id') for e in orphans]}")


def assert_tool_sequence(events: list[dict], expected: list[str]):
    actual = [e["tool"] for e in events if e.get("type") == "tool_result" and e.get("tool")]
    if actual != expected:
        raise AssertionError(f"[tools] expected {expected}, got {actual}")


def assert_replay_matches(witness: list[dict], replayed: list[dict]):
    def tool_seq(events):
        return [(e["tool"], e.get("tool_call_id", "")) for e in events if e.get("type") == "tool_result"]
    orig, replay = tool_seq(witness), tool_seq(replayed)
    if orig != replay:
        raise AssertionError(f"[replay] tool sequence differs\n  original: {orig}\n  replay:   {replay}")


def assert_no_errors(events: list[dict]):
    for e in events:
        if e.get("type") == "tool_result" and e.get("success") is False:
            raise AssertionError(f"[tools] {e['tool']} failed: {str(e.get('content', ''))[:200]}")


def assert_events_jsonl_integrity(path):
    events = [json.loads(line) for line in open(path) if line.strip()]
    assert_event_types(events, {"session_init", "user_message", "llm_response"})
    assert_seq_monotonic(events)
    assert_no_orphan_tool_results(events)
    return events


def assert_meta_matches_events(events_path, meta_path):
    with open(meta_path) as f:
        meta = json.load(f)
    events = [json.loads(line) for line in open(events_path) if line.strip()]

    actual = {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0,
              "cache_read_tokens": 0, "input_tokens": 0, "cost": 0.0}
    first_ts = last_ts = None

    for e in events:
        ts_str = e.get("ts", "")
        if ts_str:
            try:
                dt = datetime.fromisoformat(ts_str)
                if first_ts is None or dt < first_ts:
                    first_ts = dt
                if last_ts is None or dt > last_ts:
                    last_ts = dt
            except (ValueError, TypeError):
                pass

    for e in events:
        if e.get("type") == "llm_response":
            u = e.get("usage", {}) or {}
            actual["prompt_tokens"] += u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
            actual["completion_tokens"] += u.get("completion_tokens", u.get("output_tokens", 0)) or 0
            actual["cache_read_tokens"] += u.get("cache_read_tokens", 0) or 0
            actual["input_tokens"] += u.get("input_tokens", 0) or 0
            cd = u.get("cost_details") or {}
            actual["cost"] += cd.get("upstream_inference_cost", 0) or 0
        elif e.get("type") == "tool_result":
            actual["tool_calls"] += 1

    pt, crt = actual["prompt_tokens"], actual["cache_read_tokens"]
    actual["cache_rate"] = round(crt / pt, 4) if pt > 0 else 0
    actual["cost"] = round(actual["cost"], 6)

    operational = sum(1 for e in events if e.get("type") in ("llm_response", "tool_result"))
    errors = []
    if meta.get("events", 0) != operational:
        errors.append(f"events: meta={meta.get('events')} operational={operational}")
    if meta.get("tool_calls", 0) != actual["tool_calls"]:
        errors.append(f"tool_calls: meta={meta.get('tool_calls')} actual={actual['tool_calls']}")
    for k in ("prompt_tokens", "completion_tokens", "cache_read_tokens", "input_tokens"):
        mv, av = (meta.get(k, 0) or 0), (actual.get(k, 0) or 0)
        if mv != av:
            errors.append(f"{k}: meta={mv} actual={av}")
    mc, ac = (meta.get("cost", 0) or 0), actual["cost"]
    if abs(mc - ac) > 1e-6:
        errors.append(f"cost: meta={mc} actual={ac}")
    mcr, acr = (meta.get("cache_rate", 0) or 0), actual["cache_rate"]
    if abs(mcr - acr) > 0.01:
        errors.append(f"cache_rate: meta={mcr} actual={acr}")
    total_duration_ms = round((last_ts - first_ts).total_seconds() * 1000, 1) if first_ts and last_ts else 0.0
    mt = meta.get("total_duration_ms", 0) or 0
    if abs(mt - total_duration_ms) > 1.0:
        errors.append(f"total_duration_ms: meta={mt} actual={total_duration_ms}")
    if errors:
        raise AssertionError("\n".join(errors))


def assert_cross_validate(events: list[dict], meta: dict):
    errors = []
    for e in events:
        if e["type"] != "llm_response":
            continue
        u = e.get("usage", {}) or {}
        expected_cr = round(u.get("cache_read_tokens", 0) / u.get("prompt_tokens", 1), 4) if u.get("prompt_tokens") else 0.0
        if abs((e.get("cache_rate") or 0) - expected_cr) > 0.001:
            errors.append(f"llm_response seq={e['seq']} cache_rate: event={e.get('cache_rate')} expected={expected_cr}")
        cd = u.get("cost_details", {}) or {}
        expected_cost = cd.get("upstream_inference_cost", 0) or 0
        if abs((e.get("cost") or 0) - expected_cost) > 1e-10:
            errors.append(f"llm_response seq={e['seq']} cost: event={e.get('cost')} expected={expected_cost}")

    llm_total, tc_count = {}, 0
    for e in events:
        if e["type"] == "llm_response":
            u = e.get("usage", {}) or {}
            for k in ("prompt_tokens", "completion_tokens", "input_tokens", "cache_read_tokens"):
                llm_total[k] = llm_total.get(k, 0) + (u.get(k, u.get({"prompt_tokens": "input_tokens"}.get(k, ""), 0)) or 0)
            cd = u.get("cost_details", {}) or {}
            llm_total["cost"] = llm_total.get("cost", 0.0) + (cd.get("upstream_inference_cost", 0) or 0)
        elif e["type"] == "tool_result":
            tc_count += 1

    ad_total = {}
    for e in events:
        if e["type"] == "agent_done":
            for k in ("prompt_tokens", "completion_tokens", "input_tokens", "cache_read_tokens", "cost", "tool_calls", "events"):
                ad_total[k] = ad_total.get(k, 0) + (e.get(k, 0) or 0)

    for k in ("prompt_tokens", "completion_tokens", "input_tokens", "cache_read_tokens"):
        lv, av, mv = round(llm_total.get(k, 0), 2), round(ad_total.get(k, 0), 2), round(meta.get(k, 0) or 0, 2)
        if not (lv == av == mv):
            errors.append(f"{k}: llm_sum={lv} agent_done_sum={av} meta={mv}")

    for label, lv, av, mv in [
        ("cost", llm_total.get("cost", 0), ad_total.get("cost", 0), meta.get("cost", 0) or 0),
        ("tool_calls", float(tc_count), float(ad_total.get("tool_calls", 0)), float(meta.get("tool_calls", 0) or 0)),
    ]:
        if abs(lv - av) > 1e-8 or abs(av - mv) > 1e-8:
            errors.append(f"{label}: llm_sum={lv} agent_done_sum={av} meta={mv}")

    if errors:
        raise AssertionError("\n".join(errors))


def assert_meta_present(meta_path):
    with open(meta_path) as f:
        meta = json.load(f)
    required = ["events", "tool_calls", "prompt_tokens", "completion_tokens",
                "cache_read_tokens", "input_tokens", "cache_rate", "cost",
                "total_duration_ms", "status", "run_id", "created_at"]
    missing = [k for k in required if k not in meta]
    if missing:
        raise AssertionError(f"[meta] missing fields: {missing}")


def assert_meta_matches_resume_run(events_path, meta_path):
    assert_meta_matches_events(events_path, meta_path)
    with open(meta_path) as f:
        meta = json.load(f)
    total = sum(1 for _ in open(events_path) if _.strip())
    if meta.get("events", 0) != total:
        raise AssertionError(f"[meta] resume events mismatch: meta={meta.get('events')} jsonl={total}")


# ── Test helpers ──────────────────────────────────────────

def make_mock_llm_responses(responses: list[dict]) -> list[dict]:
    return responses


def build_mock_chat_model(responses: list[dict]):
    from harness.events.checkpoint import MockChatModel
    return MockChatModel(responses)


def run_with_mock(runner, task: str, responses: list[dict]) -> tuple[Path, list[dict]]:
    from ahr.factory import build_runtime
    from ahr.utils.meta import new_run_dir, write_meta
    from harness.core.subagent import SubagentRuntime, make_task_tool
    from harness.context import ContextManager
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_bash
    from harness.toolkit import HookPipeline, DenyListHook, RateLimitHook

    mock = build_mock_chat_model(responses)
    runtime = build_runtime(llm_override=mock)
    run_dir = new_run_dir()
    events_path = run_dir / "events.jsonl"
    write_meta(run_dir, {"run_id": run_dir.name, "model": "mock"})

    sub_llm = mock
    sub_ctx = ContextManager()
    tools = [read_file, write_file, list_directory, run_bash]
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    hooks.register(RateLimitHook(max_calls=100, window_sec=60.0))
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=sub_ctx, hooks=hooks)
    tools.append(make_task_tool(sub_runtime))
    setattr(runtime, "subagent_runtime", sub_runtime)
    setattr(runtime, "tools", tools)

    runner.run(task, run_dir=run_dir, events_path=events_path, runtime=runtime)
    loaded = [json.loads(line) for line in open(events_path) if line.strip()]
    return run_dir, loaded


def create_events_file(events: list[dict], path: Optional[Path] = None) -> Path:
    if path is None:
        fd, path = tempfile.mkstemp(suffix=".jsonl", prefix="e2e_fixture_")
        os.close(fd)
        path = Path(path)
    with open(path, "w") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return path


def make_session_events(
    *, system_prompt: str = "You are a helpful assistant.",
    model: str = "mock", tools: list[str] | None = None,
    llm_responses: list[dict] | None = None,
    tool_results: list[dict] | None = None,
    agent_done: bool = True,
) -> list[dict]:
    events, seq = [], [0]

    def ns():
        seq[0] += 1
        return seq[0]

    ts = datetime.now(timezone.utc).isoformat()
    events.append({"type": "session_init", "thread_id": "main", "seq": ns(),
                   "system_prompt": system_prompt, "model": model, "tools": tools or [],
                   "ts": ts, "event_version": 1})
    events.append({"type": "user_message", "thread_id": "main", "seq": ns(),
                   "content": "test task", "ts": ts, "event_version": 1})
    for resp in (llm_responses or []):
        events.append({"type": "llm_response", "thread_id": "main", "seq": ns(),
                       "content": resp.get("content", ""), "tool_calls": resp.get("tool_calls", []),
                       "usage": resp.get("usage", {}), "model": model, "ts": ts, "event_version": 1})
        for tc in (resp.get("tool_calls") or []):
            events.append({"type": "tool_result", "thread_id": "main", "seq": ns(),
                           "tool": tc["name"], "tool_call_id": tc.get("id", ""),
                           "content": tc.get("_result", ""), "success": True, "ts": ts, "event_version": 1})
    for tr in (tool_results or []):
        events.append({"type": "tool_result", "thread_id": "main", "seq": ns(),
                       "tool": tr.get("tool", ""), "tool_call_id": tr.get("tool_call_id", ""),
                       "content": tr.get("content", ""), "success": tr.get("success", True),
                       "ts": ts, "event_version": 1})
    if agent_done:
        events.append({"type": "agent_done", "thread_id": "main", "seq": ns(),
                       "events": seq[0], "tool_calls": seq[0] // 3, "total_tokens": 100,
                       "ts": ts, "event_version": 1})
    return events


def load_events_from(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]
