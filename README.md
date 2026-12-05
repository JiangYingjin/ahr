# Agent Harness Runtime

轻量级 Agent 引擎。一条命令或两行代码即可启动 LLM Agent。

```
ahr run "查一下 SKHY 最新股价"
```

```python
from ahr import Agent
print(Agent().run("查一下 SKHY 最新股价").output)
```

![ahr tui：banner、/tools、/help、/mode](assets/ahr-demo.gif)

## 它解决什么问题

- **框架太重**：只想跑一个带工具循环的 agent，却要引入整套图编排、服务端与部署依赖；
- **过程不可见**：一次运行结束后只剩最终回答，工具调用、重试、token 消耗无从复盘；
- **评测与引擎脱节**：优化提示词或上下文策略后，没有同一套用例做前后对比。

ahr 把这三件事收在一个小仓库里：可嵌入的 `Agent`、可回放的运行日志、与引擎同仓的评测集。

## 执行循环

```
用户任务
   │
   ▼
Engine (ReAct) ──► LLMClient ──► OpenAI-compatible API
   │                    │
   │◄── tool_calls ─────┘
   ▼
ToolExecutor ──► 内建工具 / 自定义 @tool / MCP Client
   │                    │
   │                    └──► bwrap 沙箱（可选）
   ▼
EventRecorder ──► events.jsonl + meta.json（可 resume / fork）
```

一次运行是一个事件流：`session_init → user_message → llm_response → tool_result → turn_done`。
状态可从事件重建，因此支持中断续跑与分叉。

## 快速开始

```bash
pip install ahr
ahr run "你好"
```

或配置 API key 后：

```bash
# 方式一：环境变量
export OPENAI_API_KEY=sk-...
export OPENAI_API_BASE=https://your-api.com/v1
export MODEL_NAME=your-model
ahr run "1+2=?"

# 方式二：配置文件 ~/.config/ahr/config.json
cat > ~/.config/ahr/config.json <<'EOF'
{"OPENAI_API_KEY": "sk-...", "OPENAI_API_BASE": "https://...", "MODEL_NAME": "your-model"}
EOF

# 方式三：.env 文件（优先级：shell env > .env > config.json）
```

## 外部引用 — 最简用法

```python
from ahr import Agent, tool

# 一行
result = Agent().run("1+2=?")
print(result.output)

# 多轮对话
agent = Agent()
agent.run("我的名字是张三")
agent.run("我叫什么名字？")      # 记得
agent.close()

# 并行任务
results = Agent().batch(["task1", "task2", "task3"], workers=3)

# 持久化到文件
agent = Agent(journal=True)
agent.run("重要任务")             # 自动写入 events.jsonl + meta.json
agent.close()

# 自定义工具
@tool
def get_weather(city: str) -> str:
    """查城市天气。

    Args:
        city: 城市名
    """
    return f"{city}: 25°C"

with Agent(tools=[get_weather]) as a:
    print(a.run("北京天气").output)
```

## 三层架构

| 类 | 位置 | 职责 | 隐喻 |
|---|------|------|------|
| `Agent` | `ahr.Agent` | public sync 入口 | 方向盘 |
| `Runtime` | `runtime.Runtime` | async 生命周期管理 | 驾驶座 |
| `Engine` | `runtime.core.agent.Engine` | 内部 ReAct 循环 | 发动机 |

## 关键决策

1. **手写 MCP Client，不套重型封装**：JSON-RPC 2.0 over stdio/HTTP 只有几百行，执行链路、超时与错误处理都可控；换框架时不必重写工具层。
2. **评测与引擎同仓**：18 个用例与引擎在同一个仓库，改上下文策略后能用同一套用例回归，不靠「感觉变好了」。
3. **事件流是唯一状态源**：`events.jsonl` 同时服务展示、恢复、分叉与用量统计，避免内存状态与落盘状态两套逻辑。
4. **`run_id` 作为主标识**：CLI、store、runs 三处统一，不再用「目录 + 时间戳」拼路径。

## 评测

仓库内置 18 条任务用例，覆盖单工具、多工具、推理、错误恢复与长上下文；改上下文策略后可用同一套用例回归。

评测同时看三类指标：完成率、端到端延迟（含 P95）与 token 消耗。公开版暂不发布具体对比数字——等评测口径（模型版本、重试策略、样本量）稳定后，再补可复现的报告。

## 边界与未做

- 不提供托管服务，不绑定任何模型供应商；
- 沙箱是进程级 bwrap 隔离，不是强安全边界；
- 评测集是仓库内固定用例，不追求公开 benchmark 排名。

## CLI

```bash
ahr run "task"                 # 执行任务（自动持久化 events.jsonl）
ahr tui                        # 交互式 REPL
ahr ps                         # 列出所有运行
ahr show <run_id>              # 查看运行详情
ahr debug config               # 检查配置
```

## 测试

```bash
pytest                           # 108 确定性测试
pytest --smoke=only              # 真实 LLM 端到端测试
pytest tests/unit/               # 纯逻辑测试
pytest tests/integration/        # Engine + MockLLMClient
```

## 项目结构

```
ahr/                              CLI + Public API
├── __init__.py                   Agent, AgentResult, run, tool, 内建工具
├── api.py                        Agent sync 包装器
├── cli.py                        argparse 入口
├── cmd_run.py                    run / resume / fork
├── cmd_ps.py                     ps
├── cmd_show.py                   show
├── cmd_approval.py               approve / reject
├── cmd_stop.py                   stop
├── cmd_debug.py                  debug
└── tui.py                       交互式 REPL（rich）

runtime/                          Agent 引擎（零 ahr 反向依赖）
├── runtime.py                    Runtime async facade
├── factory.py                    build_runtime / build_agent 构建器
├── settings.py                   Settings 数据类（零 import-time 副作用）
├── context.py                    ContextManager + SlidingWindow
├── toolkit.py                    ToolExecutor + HookPipeline
├── skills.py                     技能发现
├── guardrails.py                 输入/输出护栏
├── core/
│   ├── agent.py                  Engine — 核心 ReAct 循环
│   ├── consumer.py               EventConsumer + Printer Protocol（UI 输出解耦）
│   ├── llm.py                    LLMClient（stream/invoke）
│   └── types.py                  消息类型 + @tool 装饰器 + AgentResult
├── events/
│   ├── schema.py                 5 种事件 dataclass
│   ├── protocol.py               EventSink 协议
│   ├── recorder.py               EventRecorder + reconstruct_state
│   ├── store.py                  运行目录 / meta / 用量聚合
│   └── runs.py                   run / resume / fork 会话生命周期
└── tools/
    ├── __init__.py               default_tools()（file + shell + web_search + MCP）
    ├── builtin/                  file_ops, code_exec, web_search, task
    └── mcp/                      MCP 客户端（JSON-RPC 2.0 over stdio/HTTP）

tests/
├── unit/                         纯逻辑（~51 测试）
├── integration/                  Engine + MockLLMClient（~65 测试）
└── smoke/                        真实 LLM（1 测试）
```
