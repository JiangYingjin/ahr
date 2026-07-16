"""流式 prefetch 测试：解析出 tool call 后继续接收流，后台并发执行 tool。"""

from __future__ import annotations

from typing import AsyncIterator
from runtime.core.types import AssistantMessageChunk, tool
from runtime.core.agent import Agent, AgentConfig


@tool
def ping() -> str:
    return "pong"


def _make_mock(replies_per_call: list[list[tuple[str, list[dict]]]]):
    """返回 mock LLM，每次 astream 调用按轮产出多个 chunk。"""
    calls = iter(replies_per_call)

    class _Mock:
        _tools = None
        def with_tools(self, t):
            self._tools = t
            return self
        async def astream(self, messages) -> AsyncIterator[AssistantMessageChunk]:
            try:
                replies = next(calls)
            except StopIteration:
                return
            for content, tcc in replies:
                yield AssistantMessageChunk(content=content, tool_call_chunks=tcc)

    return _Mock()


def test_prefetch_during_stream():
    """解析 tool call 后继续收流，tool 在后台并发执行，流结束后结果立即可用。"""
    mock = _make_mock([
        # Step 1: 内容 → tool call → 更多内容（流正常走完）
        [
            ("I'll ", []),
            ("ping ", []),
            ("", [{"id": "call_ping", "name": "ping", "args": "{}", "index": 0}]),
            ("the server ", []),
            ("and get a response", []),
        ],
        # Step 2: 纯文本 → 结束
        [
            ("Done", []),
        ],
    ])
    agent = Agent(AgentConfig(tools=[ping], llm=mock))

    events = []
    async def collect():
        async for ev_type, data in agent.astream_events("ping it", "test_prefetch"):
            events.append((ev_type, data))
    import asyncio
    asyncio.run(collect())

    types = [e[0] for e in events]

    assert "tool_start" in types, "应触发 tool_start 事件"
    assert "tool_result" in types, "流结束后 tool_result 应可用"

    tool_start = [e for e in events if e[0] == "tool_start"]
    assert len(tool_start) == 1
    assert tool_start[0][1][0] == "ping"

    tool_result = [e for e in events if e[0] == "tool_result"]
    assert len(tool_result) == 1
    assert "pong" in tool_result[0][1][1]

    all_text = "".join(
        e[1][0] if isinstance(e[1], tuple) else ""
        for e in events if e[0] == "token"
    )
    assert "and get a response" in all_text, (
        "流不应被中断，tool call 后的 token 也应被消费"
    )
    assert "I'll ping the server" in all_text


def test_no_tool_no_prefetch():
    """纯文本回复：无 tool call，不触发 prefetch。"""
    mock = _make_mock([
        [("Hello world", [])],
    ])
    agent = Agent(AgentConfig(tools=[ping], llm=mock))
    events = []

    async def collect():
        async for ev_type, data in agent.astream_events("say hi", "test_no_tool"):
            events.append((ev_type, data))
    import asyncio
    asyncio.run(collect())

    types = [e[0] for e in events]
    assert "tool_start" not in types
    assert "tool_result" not in types


def test_multiple_tool_calls_parallel_prefetch():
    """2 个 tool call 在不同 chunk 到达：各自后台并行执行，流结束后一起 yield result。"""
    mock = _make_mock([
        # Step 1: 内容 → 第 1 个 tool call → 第 2 个 tool call → 更多内容
        [
            ("Let me ", []),
            ("do both", []),
            ("", [{"id": "call_a", "name": "ping", "args": "{}", "index": 0}]),
            ("", [{"id": "call_b", "name": "ping", "args": "{}", "index": 1}]),
            (" done", []),
        ],
        # Step 2: 纯文本 → 结束
        [
            ("All done", []),
        ],
    ])
    agent = Agent(AgentConfig(tools=[ping], llm=mock))

    events = []
    async def collect():
        async for ev_type, data in agent.astream_events("do two", "test_multi"):
            events.append((ev_type, data))
    import asyncio
    asyncio.run(collect())

    types = [e[0] for e in events]

    tool_starts = [e for e in events if e[0] == "tool_start"]
    assert len(tool_starts) == 2, f"应有 2 个 tool_start，实为 {len(tool_starts)}"

    tool_results = [e for e in events if e[0] == "tool_result"]
    assert len(tool_results) == 2, f"应有 2 个 tool_result，实为 {len(tool_results)}"
    for _, data in tool_results:
        assert "pong" in data[1]

    all_text = "".join(
        e[1][0] if isinstance(e[1], tuple) else ""
        for e in events if e[0] == "token"
    )
    assert "done" in all_text, "tool call 后的 token 也应被消费"


def test_timing_in_llm_response():
    """llm_response 和 agent_done 应包含 timing 指标。"""
    mock = _make_mock([
        [("Hello world", [])],
    ])
    mock._last_timing = {  # 模拟 LLMClient._last_timing 的设置
        "ttft_ms": 150.0,
        "total_duration_ms": 1200.0,
        "tps": 45.2,
        "output_tokens": 48,
        "total_chars": 12,
    }
    agent = Agent(AgentConfig(tools=[ping], llm=mock))

    events = []
    async def collect():
        async for ev_type, data in agent.astream_events("hi", "test_timing"):
            events.append((ev_type, data))
    import asyncio
    asyncio.run(collect())

    llm_resp = [e for e in events if e[0] == "llm_response"]
    assert len(llm_resp) == 1
    resp_data = llm_resp[0][1]
    assert resp_data.get("duration_ms") == 1200.0, f"duration_ms={resp_data.get('duration_ms')}"
    assert resp_data.get("ttft_ms") == 150.0, f"ttft_ms={resp_data.get('ttft_ms')}"
    assert resp_data.get("tps") == 45.2, f"tps={resp_data.get('tps')}"

    agent_done = [e for e in events if e[0] == "agent_done"]
    assert len(agent_done) >= 1
    usage = agent_done[-1][1][1].get("_usage", {}) if isinstance(agent_done[-1][1], tuple) else agent_done[-1][1].get("_usage", {})
    assert usage.get("ttft_ms") == 150.0, f"_usage.ttft_ms={usage.get('ttft_ms')}"
    assert usage.get("total_duration_ms") == 1200.0
    assert usage.get("tps") == 45.2


def test_timing_recorded_to_jsonl(tmp_path):
    """duration_ms 应写入 JSONL 文件，可在重放时读出。"""
    from runtime.events.checkpoint import MockLLMClient
    from runtime.events.recorder import EventRecorder, load_events
    from runtime.events.schema import LLMResponse
    from runtime.core.types import AssistantMessage

    mock = MockLLMClient([{"content": "Hello", "tool_calls": []}])
    mock._last_timing = {"ttft_ms": 80.0, "total_duration_ms": 500.0, "tps": 30.0, "output_tokens": 12, "total_chars": 5}
    mock._last_usage = {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22}

    events_path = tmp_path / "events.jsonl"
    events = []
    with EventRecorder(str(events_path)) as rec:
        rec.record(LLMResponse(content="Hello", tool_calls=[], usage=mock._last_usage, model="mock",
                               duration_ms=mock._last_timing["total_duration_ms"]))

    loaded = load_events(events_path)
    assert len(loaded) == 1
    ev = loaded[0]
    assert ev["type"] == "llm_response"
    assert ev.get("duration_ms") == 500.0, f"duration_ms={ev.get('duration_ms')} (预期 500.0)"

    # 2. 通过 recorded_invoke 端到端验证
    from runtime.core.agent import Agent
    from runtime.core.executor import ToolExecutor
    from ahr.factory import build_runtime

    mock2 = MockLLMClient([{"content": "Hi", "tool_calls": []}])
    mock2._last_timing = {"ttft_ms": 100.0, "total_duration_ms": 600.0, "tps": 25.0, "output_tokens": 15, "total_chars": 2}
    mock2._last_usage = {"prompt_tokens": 8, "completion_tokens": 15, "total_tokens": 23}

    runtime = build_runtime(llm_override=mock2)
    e2e_path = tmp_path / "e2e_events.jsonl"
    with EventRecorder(str(e2e_path)) as rec:
        import asyncio
        asyncio.run(runtime.recorded_invoke("test", rec, tmp_path / "run_dir"))

    loaded2 = load_events(e2e_path)
    llm_events = [e for e in loaded2 if e["type"] == "llm_response"]
    assert len(llm_events) >= 1
    assert llm_events[0].get("duration_ms") == 600.0, f"端到端 duration_ms={llm_events[0].get('duration_ms')}"
