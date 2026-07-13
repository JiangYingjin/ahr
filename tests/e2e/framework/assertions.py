"""Event structure assertions — pure functions, no I/O."""

from __future__ import annotations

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
