# Agent Harness Runtime — Event Sourcing 设计

> 面向面试官的 QA 文档。覆盖：事件溯源设计、回放/断点续跑/分叉重试、Schema 演进、与 JD 关键词映射。

---

## Q1：你的系统怎么做到可观测性？

**面试官意图**：Agent 过程可视化、数据链路完整性

### 一句话

**JSONL 是唯一事实来源。5 种事件类型 +（thread_id, seq）二元组标识，完整记录 Agent 的每一步状态变化。回放、断点续跑、分叉重试、实时展示——四件事用同一份数据。**

### 物理结构

```
~/.local/state/ahr/runs/
├── run-20260711-220000-a3f8/
│   ├── meta.json           ← 运行元信息（run_id, model, parent, fork_at）
│   ├── events.jsonl        ← 事件流（事实来源）
│   └── run.log             ← CLI 镜像（人类友好）
│
├── run-20260711-221500-f8b3/   ← 分叉出来的
│   ├── meta.json           ← {parent: "run_...a3f8", fork_at: {main: 3}}
│   ├── events.jsonl
│   └── run.log
```

每轮运行自成目录，每条事件就是一行 JSON。

### 事件类型

```
session_init    → 初始化：system_prompt + tools + model           ← 重置 messages
user_message    → 用户输入                                        ← append
llm_response    → LLM 输出（content + tool_calls + usage）         ← append + step++
tool_result     → 工具执行结果（content + tool_call_id + success） ← append
agent_done      → 运行结束（带汇总 stats）                        ← 标记完成
```

全部事件携带 `event_version: 1` 做版本锚点。

---

## Q2：5 种事件怎么重建 Agent 的完整状态？

**面试官意图**：Event Sourcing 原理、状态机设计

### 一句话

**每种事件对应 messages 列表的一种原子操作。从头重放事件序列，执行同样的操作，得到和原始 Agent 内存中完全一致的 messages 列表。**

### 重建函数

```python
def reconstruct_state(events, thread_id="main"):
    messages = []
    state = {"step_count": 0, "total_tokens": 0, "tool_calls": 0, "errors": []}

    for e in events:
        if e.get("thread_id") != thread_id:
            continue

        t = e["type"]
        if t == "session_init":
            messages = [SystemMessage(content=e["system_prompt"])]

        elif t == "user_message":
            messages.append(HumanMessage(content=e["content"]))

        elif t == "llm_response":
            tc = e.get("tool_calls", [])
            msg = AIMessage(content=e["content"], tool_calls=tc)
            if e.get("usage"):
                msg.usage_metadata = e["usage"]
            messages.append(msg)
            state["step_count"] += 1
            state["total_tokens"] += (
                e.get("usage", {}).get("total_tokens", 0)
            )
            state["tool_calls"] += len(tc)

        elif t == "tool_result":
            messages.append(ToolMessage(
                content=e["content"],
                tool_call_id=e["tool_call_id"],
                name=e.get("name", ""),
            ))

        elif t == "agent_done":
            state["done"] = True

    return messages, state
```

**不需要序列化 messages 对象。** 事件本身就是生产 messages 的指令——重建函数执行同样的指令，得到同样的 messages。

---

## Q3：并行多 Agent 的事件怎么组织？seq 在全局怎么保持唯一自增？

**面试官意图**：多 Agent 协调、分布式系统思维

### 一句话

**全局 seq 做不到，也不应该做。每个 thread（Agent）独立维护自己的 seq 自增。跨 thread 事件只通过 (thread_id, seq) 二元组关联，不硬性全局排序。**

### 数据模型

```jsonl
{"thread_id": "main",       "seq": 1, "type": "session_init",      ...}
{"thread_id": "main",       "seq": 2, "type": "user_message",      ...}
{"thread_id": "main",       "seq": 3, "type": "llm_response",      "tool_calls": [{"name":"task"}]}
{"thread_id": "worker_a",   "seq": 1, "type": "session_init",      ..., "parent_seq": 3}
{"thread_id": "worker_a",   "seq": 2, "type": "llm_response",      ...}
{"thread_id": "worker_a",   "seq": 3, "type": "tool_result",       ...}
{"thread_id": "main",       "seq": 4, "type": "user_message",      ...}
```

### 重建多 Agent 状态

```python
def reconstruct_all(events):
    threads = {tid: [] for tid in set(e["thread_id"] for e in events)}
    for e in events:
        threads[e["thread_id"]].append(e)
    for tid in threads:
        threads[tid].sort(key=lambda e: e["seq"])
        threads[tid] = reconstruct_state(threads[tid])
    return {tid: (msgs, state) for tid, (msgs, state) in threads.items()}
```

恢复时将每个 thread 的 (messages, state) 注入对应 Agent 实例的 `_sessions`。

### 对比

| 方案 | 问题 | 我的方案 |
|------|------|---------|
| 全局 seq | 多 Agent 并发写需要全局锁 | **每个 thread 独立 seq** |
| timestamp | 精度不够，并行事件区分不了 | **seq 保证 thread 内严格有序** |
| 行号 | JSON 内容含换行会移位 | seq 不依赖文件偏移 |
| UUID | 不可排序，重建时需重新排序 | seq 天然有序 |

---

## Q4：断点续跑（Resume）、分叉重试（Fork）、回放（Replay）怎么区分？

**面试官意图**：错误恢复、调试流程、工具链完整性

### 一句话

**JSONL 是唯一输入。Resume 追加到同一文件；Fork 复制到新文件再追加；Replay 读文件 + MockChatModel 重跑。三个操作对 events.jsonl 的不同加工方式。**

### 流程对比

```
Resume（续跑——中断后继续）:
  events.jsonl (seq 1-5)
  → "继续排序" 追加为 seq 6
  → Agent 加载 seq 1-5 重建状态，从 seq 6 执行
  → events.jsonl 追加 seq 6-10

Fork（分叉——从某步重试）:
  events.jsonl (seq 1-10)
  → ahr run --fork run_xxx --at main:4 "改用Python写"
  → 读 seq 1-3，写入新目录
  → Agent 从 seq 4' 执行新路径
  → run_yyy/events.jsonl (seq 1-3 + seq 4'-10')
  → run_yyy/meta.json {parent: "run_xxx", fork_at: {main: 3}}

Replay（回放——Mock LLM 重跑验证）:
  events.jsonl (seq 1-10)
  → ahr run --replay run_xxx
  → MockChatModel 从 llm_response 事件构建响应列表
  → Agent 执行，LLM 被 Mock，工具真实执行
  → 不修改 events.jsonl，仅输出分析
```

### meta.json（谱系追踪）

```json
// run_yyy/meta.json
{
  "run_id": "run-20260711-221500-f8b3",
  "model": "demo-model",
  "created_at": "2026-07-11T22:15:00+08:00",
  "parent": "run-20260711-220000-a3f8",
  "fork_at": { "main": 3 },
  "event_version": 1
}
```

---

## Q5：Schema 怎么演进？JSONL 格式升级了怎么办？

**面试官意图**：系统长期维护、向后兼容、版本管理

### 一句话

**只增字段合约——旧字段不删不改名，新字段用 .get(default) 读取。破坏性变化（几乎不会发生）加 event_version 事件级别标记。**

### 细则

规则一：字段只增不删不改名
```json
// v1 原始
{"type":"llm_response", "content":"...", "tool_calls":[]}

// v2 新增 model 字段
{"type":"llm_response", "content":"...", "tool_calls":[], "model":"claude-4"}

// v2 读者兼容 v1
model = event.get("model", "unknown")
```

规则二：如果必须破坏性变更——加 event_version
```json
// v1 → v2 如果必须改名 tool_calls → calls
{"event_version": 2, "type":"llm_response", "calls":[...]}
```

重建函数的第一行就是版本分发：
```python
if event.get("event_version", 1) == 1:
    tc = event.get("tool_calls", [])
elif event.get("event_version") == 2:
    tc = event.get("calls", [])
```

---

## Q6：这一套和 LangGraph 的持久化 / Claude Code 的 trace 有什么不同？

**面试官意图**：视野宽度、技术选型能力

### 一句话

**LangGraph 的 checkpoint 是二进制序列化（pickle），Claude Code 的 trace 是展示层日志。我的 JSONL 是设计层面的 Event Sourcing——重放能重建状态，分叉能回到任意历史点，Checkpoint 是派生品而非事实来源。**

### 对比矩阵

| 维度 | LangGraph Checkpoint | Claude Code Trace | ahr Event Sourcing |
|------|---------------------|-------------------|-------------------|
| 数据格式 | pickle 二进制 | 内部数据结构 | **JSONL 纯文本** |
| 人类可读 | ❌ 不可读 | ❌ 需工具解析 | ✅ cat + jq |
| 回放 | ❌ 序列化快照 | ❌ 无回放能力 | ✅ MockChatModel 重跑 |
| 分叉重试 | ❌ 不支持 | ❌ 不支持 | ✅ fork_at seq |
| 时间旅行 | ❌ 只能在保存点 | ❌ 不支持 | ✅ 任意事件点 |
| 版本兼容 | ❌ pickle 版本敏感 | ❌ 耦合代码版本 | ✅ event_version + .get() |
| 依赖 | langgraph-core | 整个 KiloCode | **零——只有 json 标准库** |

---

## Q7：JD 关键词覆盖矩阵

| JD 关键词 | 覆盖模块 | 一句话 |
|-----------|---------|--------|
| 可观测性 / 链路追踪 | events.jsonl + (thread_id, seq) | "每步事件结构化记录，thread_id 关联并行 Agent" |
| 回放 / Replay | MockChatModel + LLM 响应录制 | "录制即回放，不调用 LLM 秒级验证" |
| 断点续跑 / Checkpoint | reconstruct_state() + _sessions 注入 | "事件推导状态，不依赖快照" |
| Bad Case 分析 | jsonl 过滤 + seq 定位 | "找到失败 agent 的 thread_id:seq，分叉重放" |
| 效果评估 / Eval | event 聚合（step_count/tokens/errors） | "每个 run 的完整轨迹可量化分析" |
| 版本兼容 / Schema 演进 | event_version + .get(default) | "只增字段合约，不搞迁移系统" |
| 并行 Agent / 多 Agent | (thread_id, seq) 独立自增 | "每个 Agent 线程独立事件流" |

---

## Q8：你的事件时间戳是怎么设计的？ttft_ms、duration_ms、event.ts 三者什么关系？

**面试官意图**：可观测性精度、时间语义理解、异步 prefetch 对事件时间的影响

### 一句话

**三个时间概念，每个独立字段，互不替代：**

| 字段 | 含义 | 谁的时间 | 精度 |
|------|------|----------|------|
| event.ts | 事件写入 JSONL 的时钟时间 | **记录者**的时间 | ISO 秒级 |
| duration_ms | 该事件对应的操作耗时 | **操作**的时间 | 毫秒 |
| ttft_ms | LLM 首 token 延迟 | **LLM 调用**的时间 | 毫秒 |

### 详细解释

```
时间线示例（main thread，多 tool call 并行）
T+0.0s  user_message.ts = T+0.0    
T+0.7s  LLM 首 token（ttft=691ms）
T+3.5s  LLM 流结束               ← 并行启动 2 个 subagent
T+3.5s  llm_response.ts = T+3.5  ← 流结束即记录，不等 tool
         duration_ms = 3516ms → LLM 生成耗时
         ttft_ms = 691ms     → 首 token 延迟
T+3.5s  2 个 subagent 继续并行执行
T+8.5s  tool_result.ts = T+8.5   ← 流结束后，两结果即刻写入
         duration_ms = 4778      ← task 工具真实执行耗时
         duration_ms = 5909      ← 另一个 task
```

**关键决策：llm_response 必须在 gather 之前 yield：**

```
yield "llm_response", {...}        # ts = 流结束时间（T+3.5s）
await asyncio.gather(*tasks)       # 等所有 prefetch
yield "tool_result", (...)         # ts = gather 后（T+8.5s）
```

如果 llm_response 在 gather 之后 yield：llm_response.ts = T+8.5s，但 LLM 实际在 T+3.5s 就完成了。5 秒偏差会让用户误以为 LLM 响应很慢。

### 面试回答示例

> **event.ts 是记录时间，不是操作时间。llm_response 的 ts 是 LLM 结束流式输出的时刻——因为我们把 yield 放在了 await gather 之前。duration_ms 才是 LLM 调用的真实耗时。tool_result.duration_ms 记录工具执行耗时，和 ts 无关。三者独立的目的是：ts 告诉你「什么时候发生的」，duration_ms 告诉你「花了多久」。两者不同。如果只有一个字段，你会失去时间轴上的因果顺序。**

---

## Q9：你的指标怎么保证一致性？llm_sum、agent_done、meta 三层差了一个数怎么办？

**面试官意图**：工程质量意识、数据管线防腐败措施

### 一句话

**assert_cross_validate() 在每次集成测试中自动运行，逐事件汇总 llm_response 的 usage，与 agent_done 和 meta 做三层交叉验证：prompt/completion/input/cache_read/tool_calls/cost 六个指标全部匹配才算通过。**

### 验证函数

```python
def assert_cross_validate(events, meta):
    # 第一层：每条 llm_response cache_rate/cost 正确
    for e in events:
        if e["type"] == "llm_response":
            cache_rate == cache_read / prompt  ✓
            cost == cost_details.upstream_inference_cost  ✓

    # 第二层：llm_response sum == agent_done sum == meta
    for k in [prompt, completion, input, cache_read, cost, tool_calls]:
        sum(llm_response[k]) == sum(agent_done[k]) == meta[k]  ✓
```

### 发现过的数据偏差

| Bug | 影响指标 | 根因 |
|-----|---------|------|
| 子 Agent 用 input_tokens 而非 prompt_tokens 累加 | input_tokens 不一致 | usage_metadata 映射 vs _last_usage 原始值 |
| tool_calls 统计混入 llm_response | tool_calls=12 vs 5 | 脚本 bug（非数据 bug） |
| cost 在汇总层 round6 但原始值不符 | cost 差 1e-9 | 浮动点累加差异 |
| meta.events 用 count_lines 而非操作事件数 | events=21 vs 14 | 算了 session_init/agent_done 等框架事件 |

### Cost 精度策略

```
llm_response.cost = API 原始值（如 0.0000709688）  ← 事件层：原始精度
agent_done.cost   = sum(llm_cost)                    ← 汇总层：不舍入
meta.cost         = sum(llm_cost)                    ← 汇总层：不舍入
ahr viewer 显示   = cost.toFixed(6)                  ← 视图层：舍入 + $
```

原始精度在数据层流动，6 位舍入仅在显示时进行。assert_cross_validate 用 abs(a-b) > 1e-8 容差比较。

### meta.events 语义

```
meta.events = sum(agent_done.events) = 操作事件数（llm_response + tool_result）
           != count_lines(events.jsonl)              ← 那会包括 session_init/user_message/agent_done
```

为什么不是总行数：meta.events 应与 agent_done.events 语义一致——告诉用户"做了多少工作"。如果包含框架事件，用户看到 events=21 但实际只调了 7 次 LLM、执行了 5 个工具，数字就失去了意义。

---

## Q10：主线程和子 Agent 的 schema 为什么不一致？你怎么保证统一？

**面试官意图**：多线程数据管道的一致性设计

### 一句话

**历史上它们确实不一致——子 Agent 的 llm_response 缺 model、缺 cost/cache_rate，agent_done 用 steps 而非 events、缺 token 明细。后来逐个对齐：所有事件类型无论哪个 thread，schema 必须完全一致。**

### 对齐清单

| 字段 | 主线程 | 子 Agent（修复前） | 子 Agent（修复后） |
|------|--------|-------------------|-------------------|
| llm_response.model | demo-model | ❌ 缺失 | ✅ 补充 |
| llm_response.duration_ms | ✅ | ✅ | ✅ |
| llm_response.ttft_ms | ✅ | ❌ 缺失 | ✅ 补充 |
| llm_response.tps | ✅ | ❌ 缺失 | ✅ 补充 |
| llm_response.cache_rate | ✅ | ❌ 缺失 | ✅ 补充 |
| llm_response.cost | ✅ | ❌ 缺失 | ✅ 补充 |
| agent_done.events | ✅ | ❌ 用 steps | ✅ 改为 events |
| agent_done.prompt_tokens | ✅ | ❌ 缺失 | ✅ 补充 |
| agent_done.completion_tokens | ✅ | ❌ 缺失 | ✅ 补充 |
| agent_done.input_tokens | ✅ | ❌ 从 usage_metadata 映射（值不符） | ✅ 改用 _last_usage. |
| agent_done.cache_read_tokens | ✅ | ❌ 缺失 | ✅ 补充 |
| agent_done.cache_rate | ✅ | ❌ 缺失 | ✅ 补充 |
| agent_done.total_duration_ms | ✅ | ❌ 缺失 | ✅ 补充 |
| tool_result.duration_ms | ✅（prefetch 计时） | ❌ 缺失 | ✅ 补充 |

### 实现方式

主线程和子 Agent 使用不同的代码路径记录事件：
- 主线程：recorded_invoke → astream_events → rec.record(LLMResponse/ToolResult)
- 子 Agent：SubagentRuntime._arun → self.event_sink(worker_id, {...})

两个路径必须各自维护所有字段。跨线程 schema 一致的保障是 assert_cross_validate()——它不区分 thread，统一验证所有事件。子 Agent 的任何字段遗漏都会在 llm_sum == agent_done 检查中被捕获。

---

## Q11：tool_result 为什么要有 duration_ms？

**面试官意图**：可观测性粒度、工具调用性能分析

### 一句话

**run_bash 和 task（子 Agent）是耗时大头，没有 duration_ms 就无法区分「LLM 慢」还是「工具慢」。prefetch 在流期并行执行，工具耗时从 create_task 开始计时，流结束后从缓存取结果，duration_ms 记录的是真实执行时间，不受 yield 时机影响。**

### 计时点

```python
# 主线程：prefetch 在流式阶段启动
async for chunk in llm.astream(messages):
    if json_complete(args):
        _tool_tasks[cid] = asyncio.create_task(
            self._prefetch_tool(name, args, cid, _prefetch_cache)
        )
        # _prefetch_tool 内部：
        #   t0 = time.monotonic()
        #   result = await execute(...)
        #   duration = round(monotonic() - t0, 1)
        #   cache[cid] = (name, result, duration)

# 子 Agent：同步执行
_t0 = _time.monotonic()
tc_result = self.tool_executor.execute(ToolCall(...))
_dur = round((_time.monotonic() - _t0) * 1000, 1)
```

### 实测数据

```
worker_1  run_bash      3.9ms    ← 快速命令
worker_2  write_file    0.4ms    ← 极快
main      task        4778ms    ← 子 Agent 耗时 4.8s
main      task        5909ms    ← 另一个子 Agent 耗时 5.9s
```

没有 duration_ms，看到 ts 相差 5s 但不知道是什么花了这 5s。有 duration_ms 后一目了然——run_bash 和 write_file 是毫秒级，task 耗时秒级，问题出在子 Agent。
