"""Runtime facade — 可导入的 Agent Runtime 公共 API。

用法::

    from runtime import Runtime
    from runtime.core.types import AssistantMessageChunk

    async with Runtime(
        llm=my_llm_client,
        tools=[my_custom_tool],
        mode="yolo",
    ) as rt:
        async for ev in rt.stream("Do something"):
            if ev.type == "content":
                print(ev.data[0], end="")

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
        max_steps: int = 25,
    ) -> None:
        self._llm: LLMProtocol | None = llm
        self._tools: list | None = tools
        self._mode: str = mode
        self._system_prompt: str | None = system_prompt
        self._settings: Settings | None = settings
        self._agent: Engine | None = None
        self._journal: bool = journal
        self._max_steps: int = max_steps

    async def __aenter__(self) -> Runtime:
        from runtime.factory import build_runtime
        from runtime.settings import settings as _global_settings

        # 注入自定义设置到全局单例，确保所有工具（code_exec/sandbox/file_ops）正确读取
        if self._settings is not None:
            self._saved_settings = dict(_global_settings.__dict__)
            _global_settings.__dict__.update(self._settings.__dict__)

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
        from runtime.settings import settings as _global_settings
        if hasattr(self, '_saved_settings'):
            _global_settings.__dict__.update(self._saved_settings)
        self._agent = None

    # ── 公共方法 ─────────────────────────────────────

    async def run(
        self, task: str, thread_id: str = "default",
        run_id: str | None = None, max_steps: int | None = None,
    ) -> AgentResult:
        agent: Engine = self._agent
        if not agent:
            raise RuntimeError("Runtime not started. Use 'async with Runtime(...) as rt:'")
        steps = max_steps if max_steps is not None else self._max_steps
        if self._journal or run_id is not None:
            return await self._run_journal(task, thread_id, run_id, max_steps=steps)
        _, meta = await agent.recorded_invoke(task, thread_id=thread_id, max_steps=steps)
        return AgentResult.from_meta(meta)

    async def _run_journal(
        self, task: str, thread_id: str,
        run_id: str | None = None, max_steps: int = 25,
    ) -> AgentResult:
        from runtime.events.store import new_run_dir, write_meta, write_status, aggregate_usage
        from runtime.events.recorder import EventRecorder
        from runtime.events.schema import SessionInit, UserMessage

        agent = self._agent
        run_dir = new_run_dir(run_id)
        events_path = run_dir / "events.jsonl"
        model_name = agent.llm.model_name
        write_meta(run_dir, {"run_id": run_dir.name, "model": model_name})

        with EventRecorder(str(events_path), flush_interval=5) as rec:
            def sink_fn(_t, d):
                rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main"))
            agent.set_task_sink(sink_fn)
            rec.record(SessionInit(
                system_prompt=agent.system_prompt,
                tools=[t.name for t in agent.tools],
                model=model_name,
            ))
            rec.record(UserMessage(content=task))
            _, meta = await agent.recorded_invoke(task, rec, thread_id=thread_id, max_steps=max_steps)

        meta.update(aggregate_usage(events_path))
        last_output = meta.get("last_output", "")
        tool_log = meta.get("tool_log", [])
        llm_calls = meta.get("_llm_calls", 0)
        write_status(run_dir, "done", meta)
        meta["last_output"] = last_output
        meta["tool_log"] = tool_log
        meta["_llm_calls"] = llm_calls
        return AgentResult.from_meta(meta)

    def stream(
        self, task: str, thread_id: str = "default", max_steps: int = 25,
    ) -> AsyncGenerator[StreamEvent, None]:
        agent: Engine = self._agent
        if not agent:
            raise RuntimeError("Runtime not started. Use 'async with Runtime(...) as rt:'")
        return agent.astream_events(task, thread_id, max_steps)

    @property
    def agent(self) -> Engine | None:
        return self._agent
