"""ahr 公共 API — 零样板 Agent 用法。

Usage::

    from ahr import Agent

    # 一行执行
    result = Agent().run("查一下 SKHY 最新股价")
    print(result)

    # 自定义 tools（追加到默认工具之上）
    from ahr import web_search
    result = Agent(tools=[my_custom_tool]).run("Do something")
"""
from __future__ import annotations

import asyncio
from typing import Any

from runtime.core.types import AgentResult


class Agent:
    """零样板 sync Agent。

    - 自动加载 .env
    - 自动构造 LLM（从环境变量）
    - 自带默认工具集（web_search、read_file、run_bash、MCP 等）
    - 无需 ``async`` / ``await`` / ``context manager``
    """

    def __init__(self, tools: list | None = None, mode: str = "yolo") -> None:
        self._tools: list | None = tools
        self._mode: str = mode
        self._rt: Any = None

    def _ensure(self) -> None:
        if self._rt is not None:
            return
        from runtime.settings import load_env
        from runtime.core.llm import get_llm
        from runtime import Runtime

        load_env()
        self._rt = Runtime(llm=get_llm(), tools=self._tools, mode=self._mode)

    def run(self, task: str) -> AgentResult:
        """同步执行任务并返回结果。"""
        self._ensure()

        async def _a() -> AgentResult:
            async with self._rt as rt:
                return await rt.run(task)

        return asyncio.run(_a())

    def stream(self, task: str) -> Any:
        """同步生成器，逐 chunk 产出文本。"""
        self._ensure()

        async def _agen():
            async with self._rt as rt:
                async for event_type, data in rt.stream(task):
                    if event_type == "content":
                        yield data[0]

        gen = _agen()
        while True:
            try:
                yield asyncio.run(gen.__anext__())
            except StopAsyncIteration:
                break

    @property
    def last_output(self) -> str:
        """上一次 run() 的输出文本。"""
        return getattr(self, "_last", "")
