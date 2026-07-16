"""ahr 公共 API — 零样板 Agent 用法。

单轮::

    import ahr
    result = ahr.run("查一下 SKHY 最新股价")
    print(result)

    from ahr import Agent
    with Agent(model="gpt-4o", api_key="sk-...") as a:
        a.run("你好")

多轮::

    agent = Agent()
    agent.run("我的名字是张三")
    agent.run("我叫什么名字？")   # 记得
    agent.close()

并行::

    results = Agent().batch(["task1", "task2", "task3"], workers=3)

自定义工具::

    from ahr import Agent, tool

    @tool
    def get_weather(city: str) -> str:
        'Get weather for a city.'
        return f"{city}: 25 C"

    with Agent(tools=[get_weather]) as a:
        print(a.run("Beijing weather?").output)
"""
from __future__ import annotations

import asyncio
import queue
import threading
from typing import Any, Callable, Generator

from runtime.core.types import AgentResult as _AgentResult


# ── AgentResult 增强 ──────────────────────────────────


class AgentResult(_AgentResult):
    """Agent 执行结果。"""

    @property
    def tools(self) -> list[dict]:
        """本次执行调用的工具列表。"""
        return list(self.tool_results)

    @property
    def tool_names(self) -> list[str]:
        """去重的工具名列表。"""
        seen: set[str] = set()
        names: list[str] = []
        for t in self.tool_results:
            n = t.get("tool", "")
            if n and n not in seen:
                seen.add(n)
                names.append(n)
        return names

    @property
    def token_usage(self) -> dict:
        """快捷访问 token 用量。"""
        return dict(self.usage)


# ── Agent ─────────────────────────────────────────────


class Agent:
    """零样板 sync Agent。

    - 自动加载 .env（也支持显式传参）
    - 自带默认工具集（web_search、read_file、run_bash、MCP 等）
    - 支持多轮对话 / 并行任务 / 事件回调
    - 无需 ``async`` / ``await``
    """

    def __init__(
        self,
        tools: list | None = None,
        mode: str = "yolo",
        system_prompt: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> None:
        self._tools: list | None = tools
        self._mode: str = mode
        self._system_prompt: str | None = system_prompt
        self._model: str | None = model
        self._api_key: str | None = api_key
        self._api_base: str | None = api_base
        self._rt: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._callbacks: dict[str, list[Callable]] = {}

    def on(self, event: str, cb: Callable | None = None) -> Callable:
        """注册事件回调。

        支持事件: ``content``, ``tool_start``, ``tool_result``, ``llm_response``, ``reasoning``。

        Usage::

            def handler(text, full):
                print(text, end="")
            agent.on("content", handler)

            @agent.on("tool_start")
            def on_tool(name, args, call_id):
                print(f"using {name}")
        """
        if cb is not None:
            self._callbacks.setdefault(event, []).append(cb)
            return cb

        def _register(fn: Callable) -> Callable:
            self._callbacks.setdefault(event, []).append(fn)
            return fn
        return _register

    def _ensure(self) -> None:
        if self._loop is not None:
            return
        from runtime.settings import load_env, settings
        from runtime.core.llm import LLMClient, get_llm
        from runtime import Runtime

        load_env()
        if self._model or self._api_key or self._api_base:
            llm = LLMClient(
                model_name=self._model or settings.model_name,
                api_key=self._api_key or settings.openai_api_key,
                base_url=self._api_base or settings.openai_api_base,
            )
        else:
            llm = get_llm()
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._rt = Runtime(
            llm=llm, tools=self._tools, mode=self._mode,
            system_prompt=self._system_prompt,
        )
        self._loop.run_until_complete(self._rt.__aenter__())

    def run(self, task: str, thread_id: str = "default") -> AgentResult:
        """同步执行任务。同一实例的连续调用共享会话历史。"""
        self._ensure()
        raw: _AgentResult = self._loop.run_until_complete(self._rt.run(task, thread_id))
        return AgentResult(**{f.name: getattr(raw, f.name) for f in raw.__dataclass_fields__.values()})

    def stream(self, task: str, thread_id: str = "default") -> Generator[tuple[str, Any], None, None]:
        """同步事件流生成器，逐事件产出 ``(event_type, data)``。"""
        self._ensure()
        q: queue.Queue = queue.Queue(maxsize=64)
        _sentinel: object = object()

        async def _produce() -> None:
            try:
                async for event_type, data in self._rt.stream(task, thread_id):
                    q.put((event_type, data))
                    cbs = self._callbacks.get(event_type, [])
                    for cb in cbs:
                        if asyncio.iscoroutinefunction(cb):
                            await cb(*data) if isinstance(data, tuple) else await cb(data)
                        else:
                            cb(*data) if isinstance(data, tuple) else cb(data)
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

    def batch(self, tasks: list[str], workers: int = 3, thread_id_prefix: str = "batch") -> list[AgentResult]:
        """并行执行多项任务。

        Args:
            tasks: 任务描述列表。
            workers: 最大并发数。
            thread_id_prefix: 各任务的 thread_id 前缀（避免会话串扰）。

        Returns:
            对应 tasks 顺序的结果列表。
        """
        self._ensure()
        semaphore = asyncio.Semaphore(workers)

        async def _one(i: int, t: str) -> AgentResult:
            async with semaphore:
                raw = await self._rt.run(t, f"{thread_id_prefix}_{i}")
                return AgentResult(**{f.name: getattr(raw, f.name) for f in raw.__dataclass_fields__.values()})

        async def _all() -> list[AgentResult]:
            return await asyncio.gather(*[_one(i, t) for i, t in enumerate(tasks)])

        return self._loop.run_until_complete(_all())

    def close(self) -> None:
        """释放 Runtime 资源。"""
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


# ── 顶层快捷函数 ─────────────────────────────────────


def run(task: str, **kwargs: Any) -> AgentResult:
    """最快的一行执行。

    Usage::

        import ahr
        result = ahr.run("查一下股价")
        print(result)

    ``**kwargs`` 透传给 ``Agent()``（如 ``tools=`` / ``model=`` / ``system_prompt=``）。
    """
    with Agent(**kwargs) as a:
        return a.run(task)
