# 对外公开 API 面试 QA

> 技术细节拷打：设计一个面向外部项目的 Agent 运行库，接口应如何暴露？

---

## Q1: ahr 给外部项目的入口是什么？和 `Runtime` / `Engine` 怎么区分？

**A：** 三条脉络，职责正交：

```python
from ahr import Agent                           # ① 公开 sync 入口（99% 用户用这个）
from runtime import Runtime                      # ② async facade（进阶）
from runtime.core.agent import Engine            # ③ 内部引擎（扩展用）
```

| 类 | 位置 | 同步/异步 | 隐喻 | 职责 |
|---|---|---|---|---|
| `Agent` | `ahr.Agent` | sync | 方向盘 | 零样板包装器：自动 env + LLM + 事件循环 |
| `Runtime` | `runtime.Runtime` | async | 驾驶座 | async 上下文管理器，生命周期 + journal 持久化 |
| `Engine` | `runtime.core.agent.Engine` | 纯 async | 发动机 | ReAct 循环，LLM + 工具 + 事件流 |

**设计原则：用户只记一个名字。** `from ahr import Agent` 是唯一需要记住的导入，其余都是偶然复杂度。

---

## Q2: 为什么内部引擎不直接叫 `Agent`？

**A：** 这是迭代中解决的实际问题。最初内部引擎就叫 `runtime.Agent`，后来加了 public sync 包装器在 `ahr` 命名空间下也取名 `Agent`。同一个项目两个 `Agent`，IDE 跳转都不知道跳到哪个。解决方案：三层语义分离。

```
Agent     → 用户看到的方向盘（public sync）
Runtime   → 生命周期驾驶座（async context manager）
Engine    → 做功的发动机（internal ReAct loop）
```

三个词各司其职，名字即职责。

---

## Q3: 最简一行代码能做到什么？

**A：** 两行 import + run，零认知负担：

```python
from ahr import Agent
print(Agent().run("查一下 SKHY 最新股价").output)
```

内部自动完成：
1. `load_env()` — 搜索并加载 `.env`
2. `get_llm()` — 从环境变量构造 LLMClient
3. `asyncio.new_event_loop()` — 持有一个事件循环
4. `Runtime.__aenter__()` — 预进入 async 上下文
5. `build_runtime()` — 构造 Engine + 默认工具集（web_search / read_file / run_bash / MCP）
6. `Engine.recorded_invoke()` — 流式执行并输出（薄壳，委托 `EventConsumer`）

所有工具默认可用，无需用户操心。

---

## Q4: 事件循环为什么要持久化？和 `asyncio.run()` 有什么区别？

**A：** 这是多轮对话支持的关键。

```python
# ❌ 错误：每次 run() 重新进入 async with → Engine 销毁 → 上下文丢失
def run(self, task):
    async def _a():
        async with self._rt as rt:
            return await rt.run(task)
    return asyncio.run(_a())

# ✅ 正确：事件循环持久化，Engine._sessions 保持存活
def _ensure(self):
    self._loop = asyncio.new_event_loop()
    self._loop.run_until_complete(self._rt.__aenter__())

def run(self, task):
    return self._loop.run_until_complete(self._rt.run(task))  # 同一 Engine
```

`asyncio.run()` 每次都会销毁上一帧的所有 async 对象。多轮对话时 `Engine._sessions` 随引擎销毁，上下文不可能延续。

---

## Q5: 多轮对话的消息持久化怎么实现的？

**A：** `Engine._sessions` 字典以 `thread_id` 为键：

```python
async def _init_session(self, task, thread_id):
    existing = self._sessions.get(thread_id)
    if existing:
        messages = list(existing["messages"])
        messages.append(UserMessage(content=task))
        return messages, existing["state"]
    messages = [SystemMessage(prompt), UserMessage(task)]
    return messages, {"llm_calls": 0, ...}
```

```python
with Agent() as a:
    a.run("数到 3")            # _sessions["default"] 存储消息
    a.run("刚才数到几？")       # 读取同一 thread_id → 记得
```

`sessions` 是进程内内存数据。跨进程持久化用 `events.jsonl` + `resume_session()`（事件溯源），那是另一层次的能力。

---

## Q6: `stream()` 的同步生成器怎么实现的？有什么坑？

**A：** 后台线程 + 队列桥接 async→sync：

```python
def stream(self, task, thread_id="default"):
    q = queue.Queue(maxsize=64)

    async def _produce():
        async for event_type, data in self._rt.stream(task, thread_id):
            if event_type == "content":
                q.put(data[0])

    t = threading.Thread(target=lambda: self._loop.run_until_complete(_produce()))
    t.start()

    while True:
        chunk = q.get()
        if chunk is _sentinel: break
        yield chunk
```

**历史教训**：之前用 `asyncio.run(gen.__anext__())` 每帧取一个 chunk，httpx 的 `async with client.stream(...)` 在生成器被暴力销毁时抛 `RuntimeError: generator didn't stop after athrow()`。后台线程 + 队列的代价是约 100μs 线程切换延迟，但换来稳定的生命周期。

---

## Q7: `journal=True` 是怎么设计的？为什么不是 `run(journal=True)`？

**A：** `journal` 是 Agent 的能力配置（构造参数），不是 run() 的行为参数。避免 Boolean Flag 反模式。

```python
# 纯内存（默认）：零副作用
agent = Agent()
agent.run("task")

# 持久化：构造时配置
agent = Agent(journal=True)
agent.run("task")              # 自动写 events.jsonl + meta.json + status
agent.close()

# 运行时切换
agent.journal = True
agent.run("task")              # 这次持久化
```

`journal=True` 时，`Runtime._run_journal()` 自动：
1. `new_run_dir()` — 在 `~/.local/state/ahr/runs/run-YYYYMMDD-HHMMSS-ffffff/` 创建目录
2. `EventRecorder` — 打开 `events.jsonl`，每 5 秒 flush
3. 记录 `SessionInit` + `UserMessage` 事件
4. 执行 `Engine.recorded_invoke(task, sink=rec)` → 委托 `EventConsumer.consume()` 处理 UI + 持久化
5. `aggregate_usage()` — 统计 token 用量
6. `write_status()` — 写 `status` 文件

---

## Q8: `batch()` 并行执行怎么实现的？

**A：** 单个 Engine 的 `asyncio.Semaphore` 控制并发，`asyncio.gather` 聚合结果。

```python
def batch(self, tasks, workers=3):
    semaphore = asyncio.Semaphore(workers)

    async def _one(i, t):
        async with semaphore:
            return await self._rt.run(t, f"batch_{i}")

    async def _all():
        return await asyncio.gather(*[_one(i, t) for i, t in enumerate(tasks)])

    return self._loop.run_until_complete(_all())
```

各任务用独立 `thread_id`（`batch_0`、`batch_1`...）隔离会话，互不干扰。

```python
results = Agent().batch(["研报1", "研报2", "研报3"], workers=3)
for r in results:
    print(r.output[:100])
```

---

## Q9: @tool 装饰器的 schema 生成支持中文吗？

**A：** 支持。`_parse_param_descriptions` 的 regex 同时匹配 `Args:` 和 `参数:`。

```python
from ahr import tool

@tool
def add(a: int, b: int) -> int:
    """计算两数之和。

    参数:
        a: 第一个加数
        b: 第二个加数
    """
    return a + b

# 自动生成的 schema 包含 description：
# {'a': {'type': 'integer', 'description': '第一个加数'}, ...}
```

类型提示自动映射：`str→string`、`int→integer`、`float→number`、`bool→boolean`、`list[str]→array`。

---

## Q10: 和 LangChain 的设计比有什么优劣？

**A：** 设计哲学不同。LangChain 是通用框架，ahr 是轻量引擎。

| 维度 | LangChain | ahr |
|------|-----------|-----|
| 最小代码 | 5-8 行 import + 配置 | 2 行 |
| 多轮 | `RunnableWithMessageHistory` + 外部存储 | 内置 `_sessions` |
| 流式 | `stream()` 返回 Iterator | 同，sync 生成器 |
| 线程安全 | 用户自行管理 | `asyncio.Lock` 内置 |
| 工具注册 | 显式 `tool` 装饰器 + 注册 | 同 `@tool` |
| 事件持久化 | 无标准方案 | JSONL Event Sourcing 内置 |
| 跨进程 | 依赖外部存储 | `resume_session()` 从 JSONL 重建 |
| 架构层数 | 4-5 层（Runnable/Chain/Executor/Toolkit/...) | 3 层（Agent/Runtime/Engine）|

ahr 的优势在于一致性——底层 `Engine` 和顶层 `Agent` 共用同一套 `_sessions`，run / stream / 多轮 / 并行都是同一机制的不同开口。

---

## Q11: 外部用户想用 async 不用 sync 包装器怎么办？

**A：** 直接用 `runtime.Runtime`：

```python
import asyncio
from runtime import Runtime
from runtime.core.llm import get_llm
from runtime.settings import load_env

load_env()

async def main():
    async with Runtime(llm=get_llm()) as rt:
        r1 = await rt.run("数到 3")
        r2 = await rt.run("刚才做了什么？")    # 同一 Runtime → 记得
        print(r2.output)

    # 手动管理
    rt = Runtime(llm=get_llm())
    await rt.__aenter__()
    try:
        print(await rt.run("task1"))
        print(await rt.run("task2"))
    finally:
        await rt.__aexit__(None, None, None)

asyncio.run(main())
```

---

## Q12: `AgentResult` 有哪些方便属性？

**A：** `AgentResult` 是 dataclass，额外提供三个 computed property：

```python
result = Agent(tools=[web_search]).run("查一下 SKHY 最新股价")

result.output          # 最终文本输出
result.tool_names      # 用到的工具名列表（去重）→ ['web_search']
result.token_usage     # token 用量 → {'prompt_tokens': 1500, 'completion_tokens': 200, ...}
result.tools           # 完整工具调用记录（名称/参数/结果/耗时）
```

---

## Q13: 输出格式在控制台和日志中一致吗？

**A：** 一致。`Engine.recorded_invoke()` 内部通过 `EventConsumer(ConsolePrinter)` 流式输出，无前导空格、无 ANSI 码，统一使用 🔧/✅ 图标：

```
🧠 用户想查询 SKHY 股价...

🔧 [1] web_search(query="SKHY stock price")
✅ [1] web_search(...) (320ms)
  SKHY latest price: $155.80

The latest SKHY stock price is $155.80.
```

**格式约定**：
- 推理过程：`🧠 text` — 无前导空格，文本紧随图标
- 工具发起：`🔧 [n] name(args)` — 序号与结果对应
- 工具完成：`✅ [n] name(args) (dur)` — 成功绿勾，失败红叉
- 结果预览：`  line` — 2 空格缩进
- 省略 `── 完成 (x 步, x 工具调用) ──` 汇总行

CLI 路径下 stdout 被 `_Tee` 同时写入控制台和 `run.log`，两边输出完全相同。终端有颜色的需求由 `tui.py`（用 `rich`）在 `astream_events` 层独立实现。

---

## Q14: `StreamEvent` 的结构化事件是什么？

**A：** `stream()` 和 `astream_events()` 不再产出裸 `(type, data)` 元组，改产出 `StreamEvent(type, data)` 对象 + 事件类型常量：

```python
from ahr import Agent, StreamEvent, CONTENT, TOOL_START, TOOL_RESULT

with Agent() as a:
    for ev in a.stream("task"):
        if ev.type == CONTENT:
            text, full = ev.data          # IDE 可补全
        elif ev.type == TOOL_START:
            name, args, call_id = ev.data
```

**事件类型常量**（替代魔术字符串）：

| 常量 | 值 | data 结构 |
|------|----|-----------|
| `CONTENT` | `"content"` | `(chunk_text, accumulated_text)` |
| `REASONING` | `"reasoning"` | `reasoning_text` |
| `TOOL_START` | `"tool_start"` | `(name, args, call_id)` |
| `TOOL_RESULT` | `"tool_result"` | `(name, content, call_id, dur_ms)` |
| `LLM_RESPONSE` | `"llm_response"` | `response_dict` |
| `TURN_DONE` | `"turn_done"` | `(last_output, state)` |
| `DONE` | `"done"` | `state` |

常量从 `runtime.core.types` 或 `ahr` 导入（`ahr` 仅导出 `StreamEvent`，常量需从 `runtime.core.types` 导入）。

---

## Q15: `@tool` 装饰器修饰的函数现在是可调用的吗？

**A：** 是的。`ToolInfo` 实现了 `__call__`，代理到 `invoke()`：

```python
from ahr import tool, Agent

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

# 两种调用方式都支持：
result = add(a=1, b=2)          # 直接调用
result = add.invoke({"a": 1, "b": 2})  # 显式 invoke

assert callable(add)             # True
```

Agent 内部使用 `.invoke()` 路径，用户直接调用用 `__call__` 更方便。

---

## 附录：技术决策简表

| 决策 | 选项 | 选择 | 理由 |
|------|------|------|------|
| sync 包装器命名 | `Agent` / `Runner` / `Session` | `Agent` | 最直观 |
| 内部引擎命名 | `Engine` / `Runtime` / `ReActLoop` | `Engine` | 三层语义不重叠 |
| 事件循环策略 | 每帧创建 / 持久化 / 后台线程 | 持久化 | 多轮必需 |
| stream 实现 | `asyncio.run(anext())` / 线程+队列 | 线程+队列 | 避免 httpx 暴力关闭 |
| journal 设计 | 构造参数 / run() 参数 | 构造参数 | 避免 Boolean Flag 反模式 |
| 多轮隔离 | 单会话 / thread_id | `thread_id` | 灵活，支持并行会话 |
| 格式输出 | ANSI / 纯文本 / rich | 纯文本 + 🔧/✅ 图标 | 控制台与日志统一 |
| 事件流格式 | 裸 tuple | `StreamEvent` dataclass | IDE 可补全，类型安全 |
| tool 调用方式 | 仅 `.invoke()` | `__call__` 代理 | `callable(tool)` 为 True |
| journal 子 Agent | 不记录 | `set_task_sink` 注入 | 子 Agent 事件完整记录 |
| .env 加载 | import-time / 显式调用 | 显式 `load_env()` | 零 import-time 副作用 |
| Settings 传递 | 全局单例 / 显式注入 | 两种都支持 | CLI 用全局，库用显式 |

---

**相关文档**：
- `README.md` — 快速开始 + 项目结构
- `architecture.md` — 三层架构全景
- `HANDOVER.md` — 完整重构历史
- `ahr/__init__.py` — 公开 API 导出
- `ahr/api.py` — sync Agent 实现
- `runtime/runtime.py` — async Runtime facade
- `runtime/core/agent.py` — Engine 实现
