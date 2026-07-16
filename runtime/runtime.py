"""Runtime facade — 可导入的 Agent Runtime 公共 API。

用法::

    from runtime import Runtime
    from runtime.core.types import AssistantMessageChunk

    async with Runtime(
        llm=my_llm_client,
        tools=[my_custom_tool],
        mode="yolo",
    ) as rt:
        # 完整异步运行（事件流）
        async for event_type, data in rt.stream("Do something"):
            if event_type == "content":
                print(data[0], end="")

        # 或简化的结果获取
        result = await rt.run("Do something")
        print(result.output)
"""
from __future__ import annotations

import asyncio
from typing import Any, AsyncGenerator

from runtime.factory import build_runtime
from runtime.core.types import AgentResult


class Runtime:
    """Agent Runtime 的 async 上下文管理器 facade。

    封装 build_runtime → run/resume/fork 生命周期。
    CLI 工具（ahr cli）也使用同一底层。
    """

    def __init__(
        self,
        llm: object = None,
        tools: list | None = None,
        mode: str = "yolo",
        system_prompt: str | None = None,
    ) -> None:
        self._llm: object = llm
        self._tools: list | None = tools
        self._mode: str = mode
        self._system_prompt: str | None = system_prompt
        self._agent: object = None

    async def __aenter__(self) -> Runtime:
        from runtime.core.agent import Agent

        agent = build_runtime(llm_override=self._llm, mode=self._mode)
        if self._system_prompt:
            agent.system_prompt = self._system_prompt
        self._agent = agent
        return self

    async def __aexit__(self, *args: Any) -> None:
        self._agent = None

    # ── 公共方法 ─────────────────────────────────────

    async def run(self, task: str) -> AgentResult:
        """简化入口：执行任务并返回 AgentResult（等待完成）。"""
        if not self._agent:
            raise RuntimeError("Runtime not started. Use 'async with Runtime(...) as rt:'")
        return await self._agent.ainvoke(task)

    def stream(
        self,
        task: str,
        thread_id: str = "default",
        max_steps: int = 25,
    ) -> AsyncGenerator[tuple[str, Any], None]:
        """流式入口：逐事件产出 (event_type, data)。"""
        if not self._agent:
            raise RuntimeError("Runtime not started. Use 'async with Runtime(...) as rt:'")
        return self._agent.astream_events(task, thread_id, max_steps)

    @property
    def agent(self) -> object:
        """底层 Agent 实例。高级自定义使用。"""
        return self._agent