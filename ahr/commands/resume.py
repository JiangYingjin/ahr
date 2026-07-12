"""ahr resume — 向运行中注入用户消息并继续执行。"""

import asyncio
import os
import sys
from pathlib import Path

from ahr.events.schema import AgentDone, UserMessage
from ahr.events.recorder import EventRecorder, load_events, reconstruct_state
from ahr.factory import build_runtime
from ahr.commands.run import _count_existing_lines, _find_events, _run_and_record, _write_status
from harness.core.types import ToolMessage


LOG_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))
"""运行日志目录，可通过 AHR_LOG_DIR 环境变量覆盖。"""


def cmd_resume(args):
    """恢复执行：加载已有事件、重建状态、继续运行。"""
    run_dir = LOG_DIR / args.run_id if not args.run_id.startswith("/") else Path(args.run_id)
    if not run_dir.exists():
        print(f"  Error: run '{args.run_id}' not found")
        return

    events_path = _find_events(run_dir)
    events = load_events(str(events_path))
    messages, state, pending_tc = reconstruct_state(events)

    runtime = build_runtime()
    tid = f"resume_{args.run_id[:12]}"

    # 重放待处理的工具调用（之前中断未完成的）
    if pending_tc:
        print(f"  pending tool_calls: {len(pending_tc)}")
        from harness.tools.executor import ToolCall
        async def _rerun(tc):
            c = ToolCall(name=tc["name"], args=tc.get("args", {}), id=tc.get("id", ""))
            result = await asyncio.to_thread(runtime.tool_executor.execute, c)
            return tc, result
        async def _replay_all():
            return await asyncio.gather(*[_rerun(tc) for tc in pending_tc])
        results = asyncio.run(_replay_all())
        for tc, result in results:
            messages.append(ToolMessage(content=result, tool_call_id=tc.get("id", ""), name=tc["name"]))
            state["tool_calls"] += 1
        print(f"  ✅ re-executed {len(pending_tc)} pending tool call(s)")

    runtime._sessions[tid] = {"messages": messages, "state": state}

    task = args.task or ""
    if task:
        print(f"  resume {args.run_id}  step={state.get('step_count',0)}  msg=\"{task}\"")
    else:
        print(f"  resume {args.run_id}  step={state.get('step_count',0)}  (continue)")

    with EventRecorder(str(events_path), flush_interval=5) as rec:
        if task:
            rec.record(UserMessage(content=task), thread_id="main")
        tee = _Tee(run_dir / "run.log", append=True)
        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            _, meta = asyncio.run(_run_and_record(runtime, task, rec,
                                               thread_id=tid, run_dir=run_dir))
            extra = 1 if task else 0
            rec.record(AgentDone(
                events=meta["events"] + extra,
                tool_calls=meta["tool_calls"],
                total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
            ))
        finally:
            print()
            sys.stdout = old_stdout
            tee.close()
        rec.flush()
        actual = _count_existing_lines(events_path)
        total_tc = meta.get("tool_calls", 0) + len(pending_tc) if pending_tc else meta.get("tool_calls", 0)
        _write_status(run_dir, "done", {"events": actual, "tool_calls": total_tc})


class _Tee:
    """将 stdout 同时输出到终端和日志文件的 tee 实现。"""

    def __init__(self, path: Path, append: bool = False):
        self._orig = sys.stdout
        self._f = open(path, "a" if append else "w", encoding="utf-8")
    def write(self, text: str):
        self._orig.write(text); self._orig.flush()
        self._f.write(text); self._f.flush()
    def flush(self):
        self._orig.flush(); self._f.flush()
    def close(self):
        self._f.close()
