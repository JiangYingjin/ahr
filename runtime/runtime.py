"""Runtime facade — 可导入的 Agent Runtime 公共 API。

用法::

    from runtime import Runtime
    from runtime.core.types import AssistantMessageChunk

    async with Runtime(
        llm=my_llm_client,
        tools=[my_custom_tool],
        mode="yolo",
    ) as rt:
        async for event_type, data in rt.stream("Do something"):
            if event_type == "content":
                print(data[0], end="")

        result = await rt.run("Do something")
        print(result.output)
"""
from __future__ import annotations

from typing import Any, AsyncGenerator

from runtime.core.agent import Engine
from runtime.core.llm import LLMProtocol
from runtime.core.types import AgentResult, StreamEvent, DONE, TURN_DONE
from runtime.settings import Settings


class Runtime:
    """Agent Runtime 的 async 上下文管理器 facade。

    封装 Agent 生命周期。CLI 工具（ahr cli）也使用同一底层。
    """

    def __init__(
        self,
        llm: LLMProtocol | None = None,
        tools: list | None = None,
        mode: str = "yolo",
        system_prompt: str | None = None,
        settings: Settings | None = None,
        journal: bool = False,
    ) -> None:
        self._llm: LLMProtocol | None = llm
        self._tools: list | None = tools
        self._mode: str = mode
        self._system_prompt: str | None = system_prompt
        self._settings: Settings | None = settings
        self._agent: Engine | None = None
        self._journal: bool = journal

    async def __aenter__(self) -> Runtime:
        from runtime.factory import build_runtime

        agent: Engine = build_runtime(
            llm_override=self._llm,
            tools_override=self._tools,
            mode=self._mode,
            settings=self._settings,
        )
        if self._system_prompt:
            agent.system_prompt = self._system_prompt
        self._agent = agent
        return self

    async def __aexit__(self, *args: Any) -> None:
        self._agent = None

    # ── 公共方法 ─────────────────────────────────────

    async def run(self, task: str, thread_id: str = "default") -> AgentResult:
        """执行任务并返回 AgentResult。

        若 ``journal=True``（构造时设定），自动创建 run 目录、写 events.jsonl + meta.json。
        """
        agent: Engine = self._agent
        if not agent:
            raise RuntimeError("Runtime not started. Use 'async with Runtime(...) as rt:'")
        if self._journal:
            return await self._run_journal(task, thread_id)
        _, meta = await agent.recorded_invoke(task, thread_id=thread_id)
        return AgentResult(
            output=meta.get("last_output", ""),
            llm_calls=meta.get("_llm_calls", 0),
            total_tokens=meta.get("prompt_tokens", 0) + meta.get("completion_tokens", 0),
            tool_results=meta.get("tool_log", []),
            errors=meta.get("errors", []),
            usage={k: meta.get(k, 0) for k in (
                "prompt_tokens", "completion_tokens", "input_tokens",
                "cache_read_tokens", "cost",
            )},
            duration_ms=meta.get("total_duration_ms", 0.0),
        )

    async def _run_journal(self, task: str, thread_id: str) -> AgentResult:
        from runtime.events.store import new_run_dir, write_meta, write_status, aggregate_usage
        from runtime.events.recorder import EventRecorder
        from runtime.events.schema import SessionInit, UserMessage

        agent = self._agent
        run_dir = new_run_dir()
        events_path = run_dir / "events.jsonl"
        model_name = agent.llm.model_name
        write_meta(run_dir, {"run_id": run_dir.name, "model": model_name})

        with EventRecorder(str(events_path), flush_interval=5) as rec:
            sink_fn = lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main"))
            agent.set_task_sink(sink_fn)
            rec.record(SessionInit(
                system_prompt=agent.system_prompt,
                tools=[t.name for t in agent.tools],
                model=model_name,
            ))
            rec.record(UserMessage(content=task))
            _, meta = await agent.recorded_invoke(task, rec, thread_id=thread_id)

        meta.update(aggregate_usage(events_path))
        write_status(run_dir, "done", meta)
        return AgentResult(
            output=meta.get("last_output", ""),
            llm_calls=meta.get("_llm_calls", 0),
            total_tokens=meta.get("prompt_tokens", 0) + meta.get("completion_tokens", 0),
            tool_results=meta.get("tool_log", []),
            errors=meta.get("errors", []),
            usage={k: meta.get(k, 0) for k in (
                "prompt_tokens", "completion_tokens", "input_tokens",
                "cache_read_tokens", "cost",
            )},
            duration_ms=meta.get("total_duration_ms", 0.0),
        )

    def stream(
        self,
        task: str,
        thread_id: str = "default",
        max_steps: int = 25,
    ) -> AsyncGenerator[StreamEvent, None]:
        """流式入口：逐事件产出 ``StreamEvent``。"""
        agent: Engine = self._agent
        if not agent:
            raise RuntimeError("Runtime not started. Use 'async with Runtime(...) as rt:'")
        return agent.astream_events(task, thread_id, max_steps)

    @property
    def agent(self) -> Engine | None:
        """底层 Agent 实例。高级自定义使用。"""
        return self._agent
