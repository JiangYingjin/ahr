# Startup Performance

## Baseline

| Scenario | Time | Bottleneck |
|----------|------|------------|
| `agent-harness run` (cold) | ~1.5s | openai types 680ms, langchain_core 200ms, httpx 100ms |
| `agent-harness chat` (cold) | ~2.2s | above + textual 500ms, rich.markdown 100ms |

96% of cold start time comes from third-party dependencies. Project code accounts for <100ms.

## Optimizations

### 1. Top-level import → lazy inside `build_runtime()`

`cli.py` had 6 top-level `from` imports that triggered langchain/openai module loading on entry point import. Moved them inside `build_runtime()`.

**Result**: `import harness_tui.cli` from 1500ms → 3ms.

### 2. Synchronous `build_runtime()` → thread pool

`build_runtime()` is synchronous (imports + object construction). Even inside `asyncio.create_task()`, it blocks the event loop for 1.5s, freezing the Textual UI.

```python
# Before — blocks event loop 1.5s
self._runtime = build_runtime()

# After — runs in thread pool, event loop stays free
self._runtime = await asyncio.to_thread(build_runtime)
```

**Result**: TUI remains responsive during runtime initialization.

### 3. Preload on mount

`on_mount()` triggers `_preload_runtime()` immediately. The 1.5s build happens while the user reads the welcome message and types their first task — typically 3-5s.

```python
def on_mount(self):
    asyncio.create_task(self._preload_runtime())
```

**Result**: Zero perceived wait for first task in >99% of cases.

## User-perceived startup

| Metric | Before | After |
|--------|--------|-------|
| TUI visible | 2.2s | 160ms |
| UI responsive during load | ❌ frozen 2.2s | ✅ interactive immediately |
| First task delay | 0 (blocking) | 0 (preloaded while typing) |
| Event loop blocked | 1.5s | ❌ not blocked |

## Design principles

1. **Perceived speed over absolute speed**: hide 1.5s behind user's typing time rather than trying to eliminate it
2. **Don't fight ecosystem costs**: openai's 680ms is Pydantic type parsing — not optimizable. Defer it instead
3. **Never block the event loop**: any synchronous operation >10ms should go through `asyncio.to_thread`
