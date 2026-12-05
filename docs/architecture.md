# Architecture

## Overview

Agent Harness Runtime is a modular, extensible framework for building and evaluating LLM-based agents. It follows the **Harness Engineering** pattern used by ByteDance/Tencent production agent systems.

## Three-Layer Architecture

```
┌─────────────────────────────────────────────────┐
│                 ahr.Agent (sync)                 │  public API
│  load_env / get_llm / batch / journal / stream  │
│  persistent event loop + background thread      │
├─────────────────────────────────────────────────┤
│            runtime.Runtime (async)               │  async facade
│  lifecycle mgr (enter/exit) / journal run_dir   │
│  compose Engine + Tools + Hooks                 │
├─────────────────────────────────────────────────┤
│      runtime.core.consumer.EventConsumer         │  event consumer
│  Printer Protocol (ConsolePrinter/NullPrinter)  │
│  + EventSink recording + meta aggregation       │
├─────────────────────────────────────────────────┤
│          runtime.core.agent.Engine               │  core engine
│  ReAct loop / LLM call / tool exec / pure events│
│  _sessions dict for multi-turn                  │
└─────────────────────────────────────────────────┘
```

Each layer has a single responsibility. Upper layers depend on lower layers. CLI (`ahr run task`) talks to `Engine.recorded_invoke()`, which delegates all output to `EventConsumer`.

## Core Components

### 1. Agent Loop (`runtime/core/`)

An event-driven ReAct loop with streaming tool prefetch:

```
 START → [engine(invoke/astream)] ──→ [ToolExecutor] ──→ [engine] ──→ ... ──→ END
               ↑                                │
               └── conditional edge ─────────────┘
```

- **Engine**: Calls LLM via `LLMProtocol`. Supports async `astream_events()` only. `recorded_invoke()` delegates UI output + event recording to `EventConsumer(ConsolePrinter/NullPrinter, EventSink)`. Sub-agent tasks use `recorded_invoke(quiet=True)`.
- **ToolExecutor**: Async-only `aexecute()`. Dispatches async tools via `await`, sync tools via `asyncio.to_thread`.
- **Streaming prefetch**: Tool call chunks detected mid-stream via `tool_call_chunks`. Complete calls dispatched immediately via `asyncio.create_task`, results cached.
- **Sub-agent (make_task_tool)**: Creates fresh `Engine` instance per call, reuses `recorded_invoke(quiet=True)`.

### 2. Tool System (`runtime/toolkit.py` + `runtime/tools/`)

- **@tool decorator**: Pure function → `ToolInfo`. Schema auto-derived from type hints + docstring. Supports Chinese `参数:` header.
- **ToolExecutor**: `aexecute()` with retry → `to_tool_messages()`. `ToolNotFound` returns descriptive error.
- **Hook Pipeline**: DenyListHook → RateLimitHook → PlanModeHook → AskModeHook (chained, any DENY/ASK short-circuits).
- **truncate()**: Lines > 2000 or bytes > 50KB → writes to disk, returns head/tail preview.
- **Built-in tools**: file_ops, code_exec (bash), web_search (3-engine fallback), **task**.
- **MCP Client**: JSON-RPC 2.0 over stdio/HTTP.

### 3. Context Engineering (`runtime/context.py`)

- **SlidingWindow**: Keeps last N turns.
- **SummarizeWindow**: Async LLM summarization via `asyncio.create_task`.
- **DropToolOutputWindow**: Retains last K tool outputs.
- **ContextManager**: Unified `trim_messages()` dispatches to strategy.

## Data Flow

```
1. User submits task → run_session() → EventRecorder starts
2. rec.record(SessionInit) → rec.record(UserMessage)
3. Engine.recorded_invoke() → EventConsumer.consume() → LLM astream → events auto-recorded
4. LLM returns AssistantMessage (content + optional tool_calls)
5. If tool call → ToolExecutor.aexecute() → HookPipeline → result → ToolMessage
6. If answer → loop ends → TurnDone recorded with stats
7. EventRecorder closes → events.jsonl persisted → aggregate_usage()
```

## Public API Entry Points

| Entry | From | Typical Usage |
|-------|------|---------------|
| `ahr.Agent` | `from ahr import Agent` | sync, 99% of users |
| `ahr.run()` | `import ahr; ahr.run("task")` | one-liner |
| `runtime.Runtime` | `from runtime import Runtime` | async context manager |
| `runtime.Engine` | `runtime.core.agent.Engine` | embedding/extending |
| `runtime.EventConsumer` | `runtime.core.consumer.EventConsumer` | custom output handler |

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Three-layer architecture | Single responsibility: Agent (sync), Runtime (lifecycle), Engine (loop) |
| Persistent event loop | Multi-turn conversation requires Engine._sessions to survive between calls |
| `journal=True` at construction | Zero side-effects by default, explicit opt-in for persistence |
| EventConsumer + Printer Protocol | UI 逻辑从 Engine 剥离为独立 Protocol，ConsolePrinter/NullPrinter 可替换 |
| Event Sourcing over Checkpoint | JSONL append-only, inspectable, reconstructable |
| @tool decorator over BaseTool | 4-10 lines per tool vs 40-60. Schema auto-derived from type hints |
| Hook Pipeline over per-tool validation | One implementation, global effect |
| Stream prefetch on tool_call_chunks | Tool execution overlaps with LLM streaming |
| with_tools() over bind_tools() | Immutable pattern, no side effects |
| Settings as pure data class | Zero import-time I/O, injectable at construction |
| load_env() explicit call | CLI calls once at startup; library consumers skip if using direct config |
