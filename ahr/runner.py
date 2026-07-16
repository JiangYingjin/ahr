"""AgentRunner — CLI 编排。事件记录逻辑委托 runtime/events/runs.py。"""
from __future__ import annotations

import os
import sys
from multiprocessing import Process
from pathlib import Path
from typing import Optional

from runtime.core.agent import Agent
from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session, replay_session
from runtime.events.store import RunResult, new_run_dir, write_meta


class _Tee:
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


class AgentRunner:
    def __init__(self, mode: str = "yolo"):
        self.mode = mode
        self.runtime: Agent = build_runtime(mode=mode)

    def run(self, task: str, bg: bool = False,
            run_dir: Optional[Path] = None) -> RunResult:
        if bg:
            return self._run_background(task)

        if run_dir is None:
            run_dir = new_run_dir()
        tee = _Tee(run_dir / "run.log")

        print(f"  run:   {run_dir.name}", file=sys.__stdout__)
        print(f"  pid:   {os.getpid()}", file=sys.__stdout__)
        print(f"  jsonl: {run_dir / 'events.jsonl'}", file=sys.__stdout__)
        print(f"  log:   {run_dir / 'run.log'}", file=sys.__stdout__)
        print(file=sys.__stdout__)
        print(f"  task:   {task}", file=sys.__stdout__)

        old = sys.stdout
        sys.stdout = tee
        try:
            result = run_session(self.runtime, task, run_dir)
        finally:
            print(file=sys.__stdout__)
            sys.stdout = old

        print(f"  done:  {result.events} events recorded", file=sys.__stdout__)
        return result

    def _run_background(self, task: str) -> RunResult:
        run_dir = new_run_dir()
        p = Process(target=_bg_worker, args=(task, str(run_dir), self.mode))
        p.start()
        write_meta(run_dir, {"run_id": run_dir.name, "model": os.environ.get("MODEL_NAME", ""),
                              "pid": p.pid, "events": 0, "prompt_tokens": 0,
                              "completion_tokens": 0, "cache_read_tokens": 0,
                              "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})
        print(f"[background] PID: {p.pid}")
        print(f"  run:   {run_dir}")
        print(f"  log:   {run_dir / 'run.log'}")
        print(f"  jsonl: {run_dir / 'events.jsonl'}")
        return RunResult(run_dir=run_dir, status="bg")

    def resume(self, events_path: Path, run_dir: Path, task: str = "", mock_llm=None) -> RunResult:
        from runtime.events.recorder import load_events, reconstruct_state
        all_events = load_events(str(events_path))
        session = reconstruct_state(all_events)
        pending_tc = session.pending_tool_calls

        if pending_tc:
            pending_summary = "; ".join(
                f"{tc['name']}({', '.join(f'{k}={v!r}' for k, v in tc.get('args', {}).items())})"
                for tc in pending_tc)
            print(f"  ⚠ {len(pending_tc)} pending tool call(s) discarded: {pending_summary}")

        print(f"  resume {run_dir.name}  +{task!r}" if task
              else f"  resume {run_dir.name}  (continue)")

        tee = _Tee(run_dir / "run.log", append=True)
        old = sys.stdout
        sys.stdout = tee
        try:
            result = resume_session(self.runtime, events_path, run_dir, task, mock_llm)
        finally:
            sys.stdout = old

        print(f"  +{result.events} events → {events_path}")
        return result

    def fork(self, source_path: Path, at: str, task: str) -> RunResult:
        from runtime.events.store import find_events
        events_path = find_events(source_path)
        from runtime.events.recorder import load_events
        all_events = load_events(str(events_path))
        copied = sum(1 for e in all_events if e.get("thread_id") == at.split(":")[0]
                     and e.get("seq", 0) < int(at.split(":")[1]))

        result = fork_session(self.runtime, source_path, at, task)
        print(f"  fork {source_path.name}@{at} → {result.run_dir.name} ({copied} events copied)")
        print(f"  {result.events} events → {result.run_dir / 'events.jsonl'}")
        return result

    def replay(self, source_path: Path, up_to_seq: Optional[int] = None) -> RunResult:
        from runtime.events.recorder import load_events
        from runtime.events.store import count_lines, find_events
        events_path = find_events(Path(source_path))
        all_events = load_events(str(events_path))
        lines = count_lines(events_path)
        thread_seqs = len({e.get("thread_id", "main") for e in all_events})

        print(f"  replay: {lines} events from {events_path.parent.name}")
        result = replay_session(source_path, up_to_seq)
        print(f"  replayed {result.meta['replayed_steps']} steps across {thread_seqs} threads")
        return result


def _bg_worker(task: str, run_dir_str: str, mode: str) -> None:
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session
    run_dir = Path(run_dir_str)
    runtime = build_runtime(mode=mode)
    run_session(runtime, task, run_dir)
