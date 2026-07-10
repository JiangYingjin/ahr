# Architecture

## Overview

Agent Harness Runtime is a modular, extensible framework for building and evaluating LLM-based agents. It follows the **Harness Engineering** pattern used by ByteDance/Tencent production agent systems.

## Core Components

### 1. Agent Loop (`harness/core/`)

A LangGraph `StateGraph` with two nodes and a conditional edge:

```
 START → [agent] ──→ [tools] ──→ [agent] ──→ ... ──→ END
              ↑                      │
              └── conditional edge ───┘
```

- **agent node**: Invokes the LLM with bound tools. Returns either tool calls or a final answer.
- **tools node**: LangGraph's built-in `ToolNode` dispatches tool calls and returns results.
- **conditional edge**: Routes to `tools` if the last message has `tool_calls`, otherwise `END`.
- **State**: `AgentState` (TypedDict) with `messages` (using `add_messages` reducer), `step_count`, `total_tokens`, `tool_results`.

### 2. Tool System (`harness/tools/`)

- **ToolRegistry**: Manages tool lifecycle — register, discover (get_schemas), execute.
- **ToolSchema**: Data class with name, description, parameters (JSON Schema), required fields.
- **Built-in tools**: file_ops (with path traversal protection), code_exec (sandboxed subprocess), web_search.
- **MCP Client**: `MCPClientManager` wraps `langchain-mcp-adapters` to connect MCP servers over stdio/HTTP.

### 3. Memory System (`harness/memory/`)

- **Short-term**: LangGraph `MemorySaver` — checkpoints full agent state per thread.
- **Long-term**: LangGraph `Store` — persistent key-value store with vector search for cross-session memory.
- **MemoryManager**: Unified interface for both layers.

### 4. Context Engineering (`harness/context/`)

- **TokenBudget**: Calculates remaining token budget, triggers trimming when below threshold.
- **SlidingWindow**: Keeps last N turns, optionally preserving system messages.
- **SummarizeWindow**: Compresses old turns into a summary string.
- **DropToolOutputWindow**: Retains only the last K tool outputs.

### 5. Evaluation Harness (`harness/eval/`)

- **EvalRunner**: Executes test suite against agent, collecting per-case metrics.
- **Metrics**: completion_rate, avg_latency_ms, p95_latency_ms, avg_steps, total_tokens.
- **LLMAsJudge**: Scores agent trajectory quality (completion, tool_efficiency, reasoning) via LLM.
- **Reporter**: Generates markdown reports and JSON comparison against baselines.

### 6. Guardrails (`harness/guardrails/`)

- **InputValidator**: Detects prompt injection attempts.
- **OutputValidator**: Scans for sensitive information leaks (API keys, tokens, passwords).
- **HumanInLoop**: Approval gates before tool execution, with auto-approve for read-only tools.

## Data Flow

```
1. User submits task → AgentRuntime.ainvoke()
2. StateGraph starts with [agent] node
3. LLM receives messages + tool schemas → decides: answer or call tool
4. If tool call → [tools] node executes → result appended to messages → back to [agent]
5. If answer → StateGraph ends → final state returned
6. EvalRunner collects step_count, tokens, latency
7. (Optional) LLMAsJudge scores trajectory quality
```

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| StateGraph over chain | Stateful, resumable, supports loops/conditional routing |
| add_messages reducer | Append semantics preserve full conversation history |
| MCP over hardcoded tools | Standardized protocol, hot-pluggable, cross-agent reuse |
| Separate eval harness | Test suite drives iteration, enables A/B comparison |
