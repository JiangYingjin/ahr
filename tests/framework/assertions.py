"""Event structure assertions — pure functions, no I/O."""

from __future__ import annotations

import json
from collections import defaultdict


def assert_event_types(events: list[dict], required: set[str]):
    """Assert all required event types appear at least once."""
    types = {e["type"] for e in events}
    missing = required - types
    if missing:
        raise AssertionError(f"[events] missing types: {missing}")


def assert_seq_monotonic(events: list[dict], thread_id: str = ""):
    """Assert seq within each thread is strictly increasing and contiguous."""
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
    """Every tool_result must have a corresponding tool_call in llm_response."""
    call_ids = {
        tc.get("id")
        for e in events
        if e.get("type") == "llm_response"
        for tc in e.get("tool_calls", [])
    }
    orphans = [
        e for e in events
        if e.get("type") == "tool_result" and e.get("tool_call_id") not in call_ids
    ]
    if orphans:
        raise AssertionError(
            f"[events] {len(orphans)} tool_result(s) without matching tool_call: "
            f"{[e.get('tool_call_id') for e in orphans]}"
        )


def assert_tool_sequence(events: list[dict], expected: list[str]):
    """Assert tools appear in the given order (ignoring LLM-only steps).

    Args:
        events: Events from events.jsonl
        expected: e.g. ["write_file", "read_file"]
    """
    actual = [
        e["tool"] for e in events
        if e.get("type") == "tool_result" and e.get("tool")
    ]
    if actual != expected:
        raise AssertionError(
            f"[tools] expected {expected}, got {actual}"
        )


def assert_replay_matches(witness: list[dict], replayed: list[dict]):
    """Assert replay produced the same tool call sequence as the original run."""
    def tool_seq(events):
        return [
            (e["tool"], e.get("tool_call_id", ""))
            for e in events if e.get("type") == "tool_result"
        ]
    orig = tool_seq(witness)
    replay = tool_seq(replayed)
    if orig != replay:
        raise AssertionError(
            f"[replay] tool sequence differs\n"
            f"  original: {orig}\n"
            f"  replay:   {replay}"
        )


def assert_no_errors(events: list[dict]):
    """Assert no tool_result has success=False."""
    for e in events:
        if e.get("type") == "tool_result" and e.get("success") is False:
            raise AssertionError(
                f"[tools] {e['tool']} failed: {str(e.get('content', ''))[:200]}"
            )


def assert_events_jsonl_integrity(path):
    """Read events.jsonl and run all structural assertions.

    This is the "L1" entry point used by live smoke tests.
    """
    import json
    events = [
        json.loads(line) for line in open(path) if line.strip()
    ]
    assert_event_types(events, {"session_init", "user_message", "llm_response"})
    assert_seq_monotonic(events)
    assert_no_orphan_tool_results(events)
    return events

# ── Meta.json consistency assertions ──────────────────────────────


def assert_meta_matches_events(events_path, meta_path):
    """Verify meta.json aggregated fields match a fresh scan of events.jsonl.

    Catches bugs where _aggregate_usage or _write_status produce
    stale/incomplete data (e.g., subagent tokens omitted, cache_rate 0).
    """
    with open(meta_path) as f:
        meta = json.load(f)

    from datetime import datetime

    events = [
        json.loads(line) for line in open(events_path) if line.strip()
    ]

    # Manual aggregation from all events
    actual = {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0,
              "cache_read_tokens": 0, "input_tokens": 0, "cost": 0.0}
    first_ts: datetime | None = None
    last_ts: datetime | None = None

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

    pt = actual["prompt_tokens"]
    crt = actual["cache_read_tokens"]
    actual["cache_rate"] = round(crt / pt, 4) if pt > 0 else 0
    actual["cost"] = round(actual["cost"], 6)

    total_events = len(events)

    errors = []

    # Events count: meta.events should match operational events (llm + tool), not total JSONL lines
    operational = sum(1 for e in events if e.get("type") in ("llm_response", "tool_result"))
    if meta.get("events", 0) != operational:
        errors.append(f"events: meta={meta.get('events')} operational={operational} (total JSONL lines={total_events})")

    # Tool calls
    if meta.get("tool_calls", 0) != actual["tool_calls"]:
        errors.append(f"tool_calls: meta={meta.get('tool_calls')} actual={actual['tool_calls']}")

    # Token counts
    for k in ("prompt_tokens", "completion_tokens", "cache_read_tokens", "input_tokens"):
        mv = meta.get(k, 0) or 0
        av = actual.get(k, 0) or 0
        if mv != av:
            errors.append(f"{k}: meta={mv} actual={av}")

    # Cost (tolerance: float rounding)
    mc = meta.get("cost", 0) or 0
    ac = actual["cost"]
    if abs(mc - ac) > 1e-6:
        errors.append(f"cost: meta={mc} actual={ac}")

    # Cache rate (tolerance: 0.01)
    mcr = meta.get("cache_rate", 0) or 0
    acr = actual["cache_rate"]
    if abs(mcr - acr) > 0.01:
        errors.append(f"cache_rate: meta={mcr} actual={acr}")

    total_duration_ms = round((last_ts - first_ts).total_seconds() * 1000, 1) if first_ts and last_ts else 0.0
    mt = meta.get("total_duration_ms", 0) or 0
    if abs(mt - total_duration_ms) > 1.0:
        errors.append(f"total_duration_ms: meta={mt} actual={total_duration_ms}")

    if errors:
        raise AssertionError("\n".join(errors))


def assert_cross_validate(events: list[dict], meta: dict):
    """Verify llm_response-level cache_rate/cost + agent_done vs meta consistency.

    Ensures every llm_response has correctly computed cache_rate and cost,
    and that aggregated agent_done fields match meta totals.
    """
    errors = []

    # 1. Per-llm_response cache_rate and cost correctness
    for e in events:
        if e["type"] != "llm_response":
            continue
        u = e.get("usage", {}) or {}
        expected_cr = round(u.get("cache_read_tokens", 0) / u.get("prompt_tokens", 1), 4) if u.get("prompt_tokens") else 0.0
        actual_cr = e.get("cache_rate")
        if actual_cr is None or abs(actual_cr - expected_cr) > 0.001:
            errors.append(f"llm_response seq={e['seq']} cache_rate: event={actual_cr} expected={expected_cr}")

        cd = u.get("cost_details", {}) or {}
        expected_cost = cd.get("upstream_inference_cost", 0) or 0
        actual_cost = e.get("cost", 0)
        if abs(actual_cost - expected_cost) > 1e-10:
            errors.append(f"llm_response seq={e['seq']} cost: event={actual_cost} expected={expected_cost}")

    # 2. Sum of llm_response usage == agent_done totals
    llm_total = {}
    tool_result_count = 0
    for e in events:
        if e["type"] == "llm_response":
            u = e.get("usage", {}) or {}
            llm_total["prompt_tokens"] = llm_total.get("prompt_tokens", 0) + (u.get("prompt_tokens", u.get("input_tokens", 0)) or 0)
            llm_total["completion_tokens"] = llm_total.get("completion_tokens", 0) + (u.get("completion_tokens", u.get("output_tokens", 0)) or 0)
            llm_total["input_tokens"] = llm_total.get("input_tokens", 0) + (u.get("input_tokens", 0) or 0)
            llm_total["cache_read_tokens"] = llm_total.get("cache_read_tokens", 0) + (u.get("cache_read_tokens", 0) or 0)
            cd = u.get("cost_details", {}) or {}
            llm_total["cost"] = llm_total.get("cost", 0.0) + (cd.get("upstream_inference_cost", 0) or 0)
        elif e["type"] == "tool_result":
            tool_result_count += 1

    ad_total = {}
    for e in events:
        if e["type"] == "agent_done":
            for k in ("prompt_tokens", "completion_tokens", "input_tokens", "cache_read_tokens", "cost", "tool_calls", "events"):
                ad_total[k] = ad_total.get(k, 0) + (e.get(k, 0) or 0)

    for k in ("prompt_tokens", "completion_tokens", "input_tokens", "cache_read_tokens"):
        lv = round(llm_total.get(k, 0), 2)
        av = round(ad_total.get(k, 0), 2)
        mv = round(meta.get(k, 0) or 0, 2)
        if not (lv == av == mv):
            errors.append(f"{k}: llm_sum={lv} agent_done_sum={av} meta={mv}")

    lc = round(llm_total.get("cost", 0), 6)
    ac = round(ad_total.get("cost", 0), 6)
    mc = round(meta.get("cost", 0) or 0, 6)
    if abs(lc - ac) > 1e-8 or abs(lc - mc) > 1e-8:
        errors.append(f"cost: llm_sum={lc} agent_done_sum={ac} meta={mc}")

    # tool_calls = count of tool_result events in jsonl
    tc = sum(1 for e in events if e["type"] == "tool_result")
    ad_tc = ad_total.get("tool_calls", 0)
    m_tc = meta.get("tool_calls", 0) or 0
    if not (tc == ad_tc == m_tc):
        errors.append(f"tool_calls: jsonl_tool_result={tc} agent_done_sum={ad_tc} meta={m_tc}")

    if errors:
        raise AssertionError("\n".join(errors))


def assert_meta_present(meta_path):
    """Verify meta.json has all required fields."""
    with open(meta_path) as f:
        meta = json.load(f)
    required = ["events", "tool_calls", "prompt_tokens", "completion_tokens",
                "cache_read_tokens", "input_tokens", "cache_rate", "cost",
                "total_duration_ms", "status", "run_id", "created_at"]
    missing = [k for k in required if k not in meta]
    if missing:
        raise AssertionError(f"[meta] missing fields: {missing}")


def assert_meta_matches_resume_run(events_path, meta_path):
    """Specialized check for resume: events count MUST equal jsonl line count."""
    assert_meta_matches_events(events_path, meta_path)
    with open(meta_path) as f:
        meta = json.load(f)
    total = sum(1 for _ in open(events_path) if _.strip())
    if meta.get("events", 0) != total:
        raise AssertionError(
            f"[meta] resume events mismatch: meta={meta.get('events')} jsonl={total}"
        )
