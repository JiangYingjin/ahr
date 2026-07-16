"""ahr 公共 API — 零样板 Agent 用法。

单轮::

    from ahr import Agent
    result = Agent().run("查一下 SKHY 最新股价")
    print(result)

多轮（自动保持上下文）::

    agent = Agent()
    print(agent.run("我的名字是张三").output)
    print(agent.run("我叫什么名字？").output)   # 记得
    agent.close()

    # 或用上下文管理器
    with Agent() as a:
        a.run("你好")
        a.run("还记得吗？")   # 记得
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
    - 支持多轮对话（同一实例的多次 run() 共享上下文）
    - 无需 ``async`` / ``await`` / ``context manager``
    """

    def __init__(self, tools: list | None = None, mode: str = "yolo") -> None:
        self._tools: list | None = tools
        self._mode: str = mode
        self._rt: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _ensure(self) -> None:
        if self._loop is not None:
            return
        from runtime.settings import load_env
        from runtime.core.llm import get_llm
        from runtime import Runtime

        load_env()
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._rt = Runtime(llm=get_llm(), tools=self._tools, mode=self._mode)
        self._loop.run_until_complete(self._rt.__aenter__())

    def run(self, task: str, thread_id: str = "default") -> AgentResult:
        """同步执行任务。

        同一 ``Agent`` 实例的连续 ``run()`` 调用共享会话历史（thread_id 相同）。
        """
        self._ensure()
        return self._loop.run_until_complete(self._rt.run(task, thread_id))

    def stream(self, task: str, thread_id: str = "default") -> Generator[str, None, None]:
        """同步生成器，逐 chunk 产出文本。"""
        self._ensure()
        q: queue.Queue = queue.Queue(maxsize=64)
        _sentinel: object = object()

        async def _produce() -> None:
            try:
                async for event_type, data in self._rt.stream(task, thread_id):
                    if event_type == "content":
                        q.put(data[0])
            finally:
                q.put(_sentinel)

        t = threading.Thread(
            target=lambda: self._loop.run_until_complete(_produce()),
            daemon=True,
        )
        t.start()

        while True:
            chunk: Any = q.get()
            if chunk is _sentinel:
                break
            yield chunk

    def close(self) -> None:
        """释放 Runtime 资源。建议在多轮结束后调用，或使用 ``with`` 语句。"""
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.run_until_complete(self._rt.__aexit__(None, None, None))
            finally:
                self._loop.close()
        self._loop = None
        self._rt = None

    def __enter__(self) -> Agent:
        self._ensure()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def last_output(self) -> str:
        """上一次 run() 的输出文本。"""
        return getattr(self, "_last", "")
