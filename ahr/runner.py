"""AgentRunner + run metadata helpers — 统一 run/resume/fork/replay 编排。"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from runtime.core.types import StopToken
from runtime.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from runtime.events.recorder import EventRecorder, load_events, reconstruct_state
from ahr.factory import build_runtime
from runtime.core.agent import Agent
from runtime.tools.builtin.task import set_event_sink

LOG_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))


# ── Tee ──────────────────────────────────────────────────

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


# ── Meta helpers ─────────────────────────────────────────

def new_run_dir() -> Path:
    run_id = "run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]
    path = LOG_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_events(run_dir: Path) -> Path:
    return run_dir / "events.jsonl" if run_dir.is_dir() else run_dir


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return sum(1 for line in open(path) if line.strip())
    except OSError:
        return 0


def write_meta(run_dir: Path, info: dict):
    (run_dir / "meta.json").write_text(
        json.dumps({**info, "event_version": 1,
                    "created_at": datetime.now().astimezone().isoformat()},
                   ensure_ascii=False))


def write_status(run_dir: Path, status: str, meta: dict):
    parts = [status]
    for k in ("events", "tool_calls", "prompt_tokens", "completion_tokens",
              "cache_read_tokens", "input_tokens", "cache_rate", "cost",
              "total_duration_ms", "pending"):
        v = meta.get(k)
        if v is not None:
            parts.append(f"{k}={v}")
    (run_dir / "status").write_text("  ".join(parts))
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        current = json.loads(meta_path.read_text())
        current.update(meta)
        current["status"] = status
        meta_path.write_text(json.dumps(current, ensure_ascii=False))


def aggregate_usage(events_path: Path) -> dict:
    if not events_path.exists():
        return {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0,
                "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "cost": 0}
    prompt = completion = cache_read = input_t = tool_calls = events = 0
    cost = 0.0
    first_ts = last_ts = None
    for line in open(events_path):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts_str = e.get("ts", "")
        if ts_str:
            try:
                dt = datetime.fromisoformat(ts_str)
                if first_ts is None or dt < first_ts:
                    first_ts = dt
                if last_ts is None or dt > last_ts:
                    last_ts = dt
            except (ValueError, TypeError):
                pass
        if e.get("type") == "llm_response":
            events += 1
            u = e.get("usage", {}) or {}
            prompt += u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
            completion += u.get("completion_tokens", u.get("output_tokens", 0)) or 0
            cache_read += u.get("cache_read_tokens", 0) or 0
            input_t += u.get("input_tokens", 0) or 0
            cd = u.get("cost_details") or {}
            cost += cd.get("upstream_inference_cost", 0) or 0
        elif e.get("type") == "tool_result":
            events += 1
            tool_calls += 1
    total_duration_ms = round((last_ts - first_ts).total_seconds() * 1000, 1) if first_ts and last_ts else 0.0
    return {
        "events": events, "prompt_tokens": prompt, "completion_tokens": completion,
        "tool_calls": tool_calls, "cache_read_tokens": cache_read, "input_tokens": input_t,
        "cache_rate": round(cache_read / prompt, 4) if prompt else 0,
        "cost": cost, "total_duration_ms": total_duration_ms,
    }


# ── Runner ────────────────────────────────────────────────

@dataclass
class RunResult:
    run_dir: Path
    events: int = 0
    tool_calls: int = 0
    status: str = ""
    meta: dict = field(default_factory=dict)
    output: str = ""


class AgentRunner:
    def __init__(self, mode: str = "yolo"):
        self.mode = mode

    def build_runtime(self, mock_llm=None) -> Agent:
        return build_runtime(llm_override=mock_llm, mode=self.mode)

    def run(self, task: str, bg: bool = False,
            run_dir: Optional[Path] = None,
            events_path: Optional[Path] = None,
            runtime=None) -> RunResult:
        if bg:
            return self._run_background(task)

        if not (events_path and run_dir):
            run_dir = new_run_dir()
            events_path = run_dir / "events.jsonl"
            write_meta(run_dir, {"run_id": run_dir.name, "model": os.environ.get("MODEL_NAME", ""),
                                  "events": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                  "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})
        runtime = runtime or self.build_runtime()

        llm = getattr(runtime, "llm", None)
        real_model = getattr(llm, "model_name", "") if llm else ""
        if real_model:
            try:
                m = json.loads((run_dir / "meta.json").read_text())
                m["model"] = real_model
                (run_dir / "meta.json").write_text(json.dumps(m, ensure_ascii=False))
            except (json.JSONDecodeError, OSError):
                pass

        tee = _Tee(run_dir / "run.log")
        print(f"  run:   {run_dir.name}", file=sys.__stdout__)
        print(f"  pid:   {os.getpid()}", file=sys.__stdout__)
        print(f"  jsonl: {events_path}", file=sys.__stdout__)
        print(f"  log:   {run_dir / 'run.log'}", file=sys.__stdout__)
        print(file=sys.__stdout__)

        with EventRecorder(str(events_path), flush_interval=5) as rec:
            old_stdout = sys.stdout
            set_event_sink(lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main")))
            sys.stdout = tee
            try:
                model = getattr(llm, "model_name", os.environ.get("MODEL_NAME", ""))
                rec.record(SessionInit(system_prompt=getattr(runtime, "system_prompt", ""),
                                        tools=[t.name for t in getattr(runtime, "tools", [])], model=model))
                rec.record(UserMessage(content=task))
                print(f"  task:   {task}")
                print(f"  model:  {model}")
                _, meta = asyncio.run(runtime.recorded_invoke(task, rec, run_dir=run_dir))
                rec.record(AgentDone(
                    events=meta["events"], tool_calls=meta["tool_calls"],
                    total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
                    prompt_tokens=meta["prompt_tokens"], completion_tokens=meta["completion_tokens"],
                    input_tokens=meta["input_tokens"], cache_read_tokens=meta["cache_read_tokens"],
                    cache_rate=round(meta["cache_read_tokens"] / meta["prompt_tokens"], 4) if meta["prompt_tokens"] else 0,
                    cost=meta.get("cost", 0), total_duration_ms=meta.get("total_duration_ms", 0.0),
                ))
            finally:
                print()
                sys.stdout = old_stdout

        meta.update(aggregate_usage(events_path))
        write_status(run_dir, "done", meta)
        print(f"  done:  {rec.count} events recorded", file=sys.__stdout__)
        return RunResult(run_dir=run_dir, events=meta["events"],
                         tool_calls=meta["tool_calls"], status="done", meta=meta)

    def _run_background(self, task: str) -> RunResult:
        import subprocess
        run_dir = new_run_dir()
        events_path = run_dir / "events.jsonl"
        proc = subprocess.Popen(
            [sys.executable, "-m", "ahr", "run", task, "--record", str(events_path), "--mode", self.mode],
            stdout=open(run_dir / "run.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        )
        write_meta(run_dir, {"run_id": run_dir.name, "model": os.environ.get("MODEL_NAME", ""),
                              "pid": proc.pid, "events": 0, "prompt_tokens": 0,
                              "completion_tokens": 0, "cache_read_tokens": 0,
                              "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})
        print(f"[background] PID: {proc.pid}")
        print(f"  run:   {run_dir}")
        print(f"  log:   {run_dir / 'run.log'}")
        print(f"  jsonl: {events_path}")
        return RunResult(run_dir=run_dir, status="bg")

    def resume(self, events_path: Path, run_dir: Path, task: str = "", mock_llm=None) -> RunResult:
        all_events = load_events(str(events_path))
        session = reconstruct_state(all_events)
        messages, state = session.messages, session.state
        pending_tc = session.pending_tool_calls

        if pending_tc:
            pending_summary = "; ".join(
                f"{tc['name']}({', '.join(f'{k}={v!r}' for k, v in tc.get('args', {}).items())})"
                for tc in pending_tc)
            print(f"  ⚠ {len(pending_tc)} pending tool call(s) discarded (user stopped): {pending_summary}")
            for msg in reversed(messages):
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    msg.tool_calls = [tc for tc in msg.tool_calls
                                      if not any(ptc["id"] == tc.get("id") for ptc in pending_tc)]
                    break

        runtime = self.build_runtime(mock_llm=mock_llm)
        thread_id = "main"
        runtime._sessions[thread_id] = {"messages": messages, "state": state}
        print(f"  resume {run_dir.name}  llm_calls={state.get('llm_calls', 0)}  (continue)" if not task
              else f"  resume {run_dir.name}  llm_calls={state.get('llm_calls', 0)}  msg=\"{task}\"")

        tee = _Tee(run_dir / "run.log", append=True)
        with EventRecorder(str(events_path), flush_interval=5) as rec:
            set_event_sink(lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main")))
            old_stdout = sys.stdout
            sys.stdout = tee
            try:
                if task:
                    rec.record(UserMessage(content=task))
                _, meta = asyncio.run(runtime.recorded_invoke(task or "continue", rec, run_dir=run_dir, thread_id=thread_id))
                rec.record(AgentDone(events=meta["events"] + (1 if task else 0),
                                      tool_calls=meta["tool_calls"],
                                      total_tokens=meta["prompt_tokens"] + meta["completion_tokens"]))
            finally:
                print()
                sys.stdout = old_stdout

        rec.flush()
        actual = count_lines(events_path)
        usage = aggregate_usage(events_path)
        write_status(run_dir, "done", {"events": actual, "tool_calls": usage["tool_calls"],
                       "prompt_tokens": usage["prompt_tokens"],
                       "completion_tokens": usage["completion_tokens"],
                       "cache_rate": usage["cache_rate"], "cost": usage["cost"]})
        print(f"  +{rec.count} events → {events_path}")
        return RunResult(run_dir=run_dir, events=actual, tool_calls=usage["tool_calls"], status="done", meta=meta)

    def fork(self, source_path: Path, at: str, task: str) -> RunResult:
        events_path = find_events(source_path)
        all_events = load_events(str(events_path))
        thread_id, seq_str = at.split(":")
        fork_seq = int(seq_str)
        session = reconstruct_state(all_events, thread_id=thread_id, up_to_seq=fork_seq)
        messages, state = session.messages, session.state

        new_dir = new_run_dir()
        new_events = new_dir / "events.jsonl"
        write_meta(new_dir, {"run_id": new_dir.name, "model": state.get("model", ""),
                              "parent": source_path.name, "fork_at": {thread_id: fork_seq}})
        copied = 0
        with open(new_events, "w") as f:
            for e in all_events:
                if e.get("thread_id") != thread_id:
                    continue
                if e.get("seq", 0) >= fork_seq:
                    break
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
                copied += 1

        runtime = self.build_runtime()
        runtime._sessions["fork"] = {"messages": messages, "state": state}
        print(f"  fork {source_path.name}@{at} → {new_dir.name} ({copied} events copied)")

        with EventRecorder(str(new_events), flush_interval=5) as rec:
            set_event_sink(lambda _t, d: rec.record_raw(d.get("type", "?"), d, thread_id=d.get("thread_id", "main")))
            rec.record(UserMessage(content=task))
            _, meta = asyncio.run(runtime.recorded_invoke(task, rec, "fork"))
            rec.record(AgentDone(events=meta["events"] + 1, tool_calls=meta["tool_calls"],
                                  total_tokens=meta["prompt_tokens"] + meta["completion_tokens"]))
        actual = count_lines(new_events)
        write_status(new_dir, "done", {"events": actual})
        print(f"  {rec.count} events → {new_events}")
        return RunResult(run_dir=new_dir, events=actual, tool_calls=meta["tool_calls"], status="done", meta=meta)

    def replay(self, source_path: Path, up_to_seq: Optional[int] = None) -> RunResult:
        from runtime.events.checkpoint import MockChatModel
        events_path = find_events(Path(source_path))
        all_events = load_events(str(events_path))
        thread_seqs: dict[str, int] = {}
        for e in all_events:
            tid = e.get("thread_id", "main")
            seq = e.get("seq", 0)
            thread_seqs[tid] = max(thread_seqs.get(tid, 0), seq)

        run_dir = events_path.parent
        lines = count_lines(events_path)
        print(f"  replay: {lines} events from {run_dir.name}")

        total = 0
        for tid, max_seq in sorted(thread_seqs.items()):
            mock = MockChatModel.from_events(all_events, thread_id=tid)
            runtime = self.build_runtime(mock_llm=mock)
            session = reconstruct_state(all_events, thread_id=tid, up_to_seq=up_to_seq)
            runtime._sessions[tid] = {"messages": session.messages, "state": session.state}
            async def _count():
                c = 0
                async for _ in runtime.astream_events("", tid):
                    c += 1
                return c
            total += asyncio.run(_count())

        print(f"  replayed {total} steps across {len(thread_seqs)} threads")
        return RunResult(run_dir=run_dir, status="replay_done", meta={"replayed_steps": total})
