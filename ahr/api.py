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
import queue
import threading
from typing import Any, Generator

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

    def stream(self, task: str) -> Generator[str, None, None]:
        """同步生成器，逐 chunk 产出文本。

        后台线程维持单个事件循环，避免 ``asyncio.run()`` 帧切换导致的 httpx 生成器暴力关闭。
        """
        self._ensure()
        q: queue.Queue = queue.Queue(maxsize=64)
        _sentinel: object = object()

        async def _produce() -> None:
            try:
                async with self._rt as rt:
                    async for event_type, data in rt.stream(task):
                        if event_type == "content":
                            q.put(data[0])
            finally:
                q.put(_sentinel)

        t = threading.Thread(target=lambda: asyncio.run(_produce()), daemon=True)
        t.start()

        while True:
            chunk: Any = q.get()
            if chunk is _sentinel:
                break
            yield chunk  # type: ignore[misc]

    @property
    def last_output(self) -> str:
        """上一次 run() 的输出文本。"""
        return getattr(self, "_last", "")
