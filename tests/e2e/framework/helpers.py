"""Test helpers — event generation, fixture loading, MockChatModel setup."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from harness.events.recorder import EventRecorder, reconstruct_state
from harness.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from ahr.core.runner import AgentRunner
from ahr.utils.meta import new_run_dir, write_meta


def make_mock_llm_responses(responses: list[dict]) -> list[dict]:
    """Create MockChatModel-ready responses.

    Each response is an llm_response event dict.
    Example::
        make_mock_llm_responses([
            {"content": "Let me check.", "tool_calls": []},
            {"content": "", "tool_calls": [{"name": "read_file", "args": {"path": "x.txt"}}]},
        ])
    """
    return responses


def build_mock_chat_model(responses: list[dict]):
    """Create a MockChatModel from canned responses."""
    from harness.events.checkpoint import MockChatModel
    return MockChatModel(responses)


def run_with_mock(runner: AgentRunner, task: str,
                  responses: list[dict]) -> tuple[Path, list[dict]]:
    """Run agent with MockChatModel, return (run_dir, events).

    This is the core deterministic execution path: no real LLM, no network.
    """
    from ahr.factory import build_runtime
    mock = build_mock_chat_model(responses)
    runtime = build_runtime(llm_override=mock)
    run_dir = new_run_dir()
    events_path = run_dir / "events.jsonl"
    write_meta(run_dir, {"run_id": run_dir.name, "model": "mock"})

    # Manually inject mock into the runtime's subagent too
    from harness.core.subagent import SubagentRuntime, make_task_tool
    from harness.context.manager import ContextManager
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_bash
    sub_llm = mock
    sub_ctx = ContextManager()
    tools = [read_file, write_file, list_directory, run_bash]
    from harness.tools.hooks import HookPipeline, DenyListHook, RateLimitHook
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    hooks.register(RateLimitHook(max_calls=100, window_sec=60.0))
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=sub_ctx, hooks=hooks)
    tools.append(make_task_tool(sub_runtime))
    setattr(runtime, "subagent_runtime", sub_runtime)
    setattr(runtime, "tools", tools)

    runner.run(task, run_dir=run_dir, events_path=events_path, runtime=runtime)

    loaded = [
        json.loads(line) for line in open(events_path) if line.strip()
    ]
    return run_dir, loaded


def create_events_file(events: list[dict], path: Optional[Path] = None) -> Path:
    """Write events list to a JSONL file. Returns path."""
    if path is None:
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".jsonl", prefix="e2e_fixture_")
        os.close(fd)
        path = Path(path)
    with open(path, "w") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return path


def make_session_events(
    *, system_prompt: str = "You are a helpful assistant.",
    model: str = "mock",
    tools: list[str] | None = None,
    llm_responses: list[dict] | None = None,
    tool_results: list[dict] | None = None,
    agent_done: bool = True,
) -> list[dict]:
    """Programmatically create a complete events.jsonl list.

    For stop/resume testing where you need known events without
    actually running the agent.
    """
    events = []
    seq = 0

    def next_seq():
        nonlocal seq
        seq += 1
        return seq

    events.append({
        "type": "session_init", "thread_id": "main", "seq": next_seq(),
        "system_prompt": system_prompt, "model": model, "tools": tools or [],
        "ts": datetime.now(timezone.utc).isoformat(), "event_version": 1,
    })
    events.append({
        "type": "user_message", "thread_id": "main", "seq": next_seq(),
        "content": "test task", "ts": datetime.now(timezone.utc).isoformat(), "event_version": 1,
    })

    for resp in (llm_responses or []):
        events.append({
            "type": "llm_response", "thread_id": "main", "seq": next_seq(),
            "content": resp.get("content", ""),
            "tool_calls": resp.get("tool_calls", []),
            "usage": resp.get("usage", {}),
            "model": model,
            "ts": datetime.now(timezone.utc).isoformat(), "event_version": 1,
        })
        for tc in (resp.get("tool_calls") or []):
            events.append({
                "type": "tool_result", "thread_id": "main", "seq": next_seq(),
                "tool": tc["name"],
                "tool_call_id": tc.get("id", ""),
                "content": tc.get("_result", ""),
                "success": True,
                "ts": datetime.now(timezone.utc).isoformat(), "event_version": 1,
            })

    for tr in (tool_results or []):
        events.append({
            "type": "tool_result", "thread_id": "main", "seq": next_seq(),
            "tool": tr.get("tool", ""),
            "tool_call_id": tr.get("tool_call_id", ""),
            "content": tr.get("content", ""),
            "success": tr.get("success", True),
            "ts": datetime.now(timezone.utc).isoformat(), "event_version": 1,
        })

    if agent_done:
        events.append({
            "type": "agent_done", "thread_id": "main", "seq": next_seq(),
            "events": seq, "tool_calls": seq // 3, "total_tokens": 100,
            "ts": datetime.now(timezone.utc).isoformat(), "event_version": 1,
        })

    return events


def load_events_from(path: Path) -> list[dict]:
    import json
    return [json.loads(line) for line in open(path) if line.strip()]
