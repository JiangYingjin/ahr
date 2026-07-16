"""AgentRunner — CLI 编排。事件记录委托 runtime/events/runs.py。"""
from __future__ import annotations

import os
import sys
from multiprocessing import Process
from pathlib import Path
from typing import Optional

from runtime.core.agent import Agent
from runtime.factory import build_runtime
from runtime.events.runs import run_session, resume_session, fork_session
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

        print(f"  run:   {run_dir.name}", file=sys.__stdout__)
        print(f"  pid:   {os.getpid()}", file=sys.__stdout__)
        print(f"  jsonl: {run_dir / 'events.jsonl'}", file=sys.__stdout__)
        print(f"  log:   {run_dir / 'run.log'}", file=sys.__stdout__)
        print(file=sys.__stdout__)

        tee = _Tee(run_dir / "run.log")
        old = sys.stdout
        sys.stdout = tee
        try:
            return run_session(self.runtime, task, run_dir)
        finally:
            sys.stdout = old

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
        tee = _Tee(run_dir / "run.log", append=True)
        old = sys.stdout
        sys.stdout = tee
        try:
            return resume_session(self.runtime, events_path, run_dir, task, mock_llm)
        finally:
            sys.stdout = old

    def fork(self, source_path: Path, at: str, task: str) -> RunResult:
        return fork_session(self.runtime, source_path, at, task)


def _bg_worker(task: str, run_dir_str: str, mode: str) -> None:
    from runtime.factory import build_runtime
    from runtime.events.runs import run_session
    run_dir = Path(run_dir_str)
    runtime = build_runtime(mode=mode)
    run_session(runtime, task, run_dir)
