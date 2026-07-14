"""Deterministic replay: unique behaviors — reproduces events, handles empty."""

from tests.framework.helpers import run_with_mock, load_events_from
from tests.framework.assertions import assert_replay_matches


def test_replay_matches_original(runner, tmp_path):
    responses = [
        {"content": "", "tool_calls": [
            {"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "c1"},
        ]},
        {"content": "Done", "tool_calls": []},
    ]
    run_dir, events = run_with_mock(runner, "read", responses)
    runner.replay(run_dir / "events.jsonl")
    replayed = load_events_from(run_dir / "events.jsonl")
    assert_replay_matches(events, replayed)


def test_replay_empty_events(runner, tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    runner.replay(empty)  # no crash
