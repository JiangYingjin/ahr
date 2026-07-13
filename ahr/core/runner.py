"""AgentRunner — 统一 run/resume/fork/replay 编排。

将所有 _cmd_* 函数的编排逻辑集中到这里。CLI handler 只做参数解析 + 委托。"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ahr.core.tee import Tee
from ahr.core.stop_token import StopToken
from ahr.events.schema import SessionInit, UserMessage, LLMResponse, ToolResult, AgentDone
from ahr.events.recorder import EventRecorder, load_events, reconstruct_state
from ahr.factory import build_runtime
from harness.core.agent import Agent


def _count_existing_lines(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return sum(1 for line in open(path) if line.strip())
    except OSError:
        return 0


def _aggregate_usage(events_path: Path) -> dict:
    """Aggregate token usage, tool_calls, cache_rate, cost from ALL events.

    Reads events.jsonl and sums usage across all threads.
    This is necessary because subagent (worker) events bypass _record_stream.
    """
    import json
    if not events_path.exists():
        return {"prompt_tokens": 0, "completion_tokens": 0, "tool_calls": 0,
                "cache_read_tokens": 0, "input_tokens": 0, "cache_rate": 0, "cost": 0}

    prompt = 0
    completion = 0
    cache_read = 0
    input_t = 0
    cache_rate_sum = 0.0
    cache_count = 0
    tool_calls = 0
    cost = 0.0

    for line in open(events_path):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue

        if e.get("type") == "llm_response":
            u = e.get("usage", {}) or {}
            prompt += u.get("prompt_tokens", 0) or 0
            completion += u.get("completion_tokens", 0) or 0
            crt = u.get("cache_read_tokens", 0) or 0
            cache_read += crt
            it = u.get("input_tokens", 0) or 0
            input_t += it
            cr = u.get("cache_rate")
            if cr is not None and isinstance(cr, (int, float)):
                cache_rate_sum += float(cr)
                cache_count += 1
            elif crt > 0 and it > 0:
                cache_rate_sum += crt / (crt + it)
                cache_count += 1
            cost += u.get("cost", 0) or 0

        elif e.get("type") == "tool_result":
            tool_calls += 1

    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "tool_calls": tool_calls,
        "cache_read_tokens": cache_read,
        "input_tokens": input_t,
        "cache_rate": round(cache_rate_sum / cache_count, 4) if cache_count else 0,
        "cost": round(cost, 6),
    }


def _find_events(run_dir: Path) -> Path:
    return run_dir / "events.jsonl" if run_dir.is_dir() else run_dir


def _new_run_dir() -> Path:
    LOG_DIR = Path(os.environ.get("AHR_LOG_DIR", str(Path.home() / "log" / "ahr" / "runs")))
    run_id = "run_" + __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]
    path = LOG_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_meta(run_dir: Path, info: dict):
    (run_dir / "meta.json").write_text(
        json.dumps({**info, "event_version": 1,
                    "created_at": __import__("datetime").datetime.now().astimezone().isoformat()},
                   ensure_ascii=False)
    )


def _write_status(run_dir: Path, status: str, meta: dict):
    parts = [status]
    for k in ("events", "tool_calls", "prompt_tokens", "completion_tokens",
              "cache_read_tokens", "input_tokens", "cache_rate", "cost", "pending"):
        v = meta.get(k)
        if v is not None:
            parts.append(f"{k}={v}")
    (run_dir / "status").write_text("  ".join(parts))
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        current = json.loads(meta_path.read_text())
        current.update(meta)
        current["status"] = status
        current.pop("step", None)
        meta_path.write_text(json.dumps(current, ensure_ascii=False))


@dataclass
class RunResult:
    run_dir: Path
    events: int = 0
    tool_calls: int = 0
    status: str = ""
    meta: dict = field(default_factory=dict)
    output: str = ""


class AgentRunner:
    """Unified runner for all execution modes.

    Usage::

        runner = AgentRunner(mode="yolo")
        result = runner.run("write hello to file", bg=False)

        result = runner.resume("/path/to/run_dir")
        result = runner.fork("/path/to/source", "main:5", "new task")
        result = runner.replay("/path/to/events.jsonl")
    """

    def __init__(self, mode: str = "yolo"):
        self.mode = mode

    def build_runtime(self, mock_llm=None) -> Agent:
        return build_runtime(llm_override=mock_llm, mode=self.mode)

    # ── Core async event loop ──────────────────────────────────────────

    async def _record_stream(
        self, runtime: Agent, task: str, rec: EventRecorder,
        thread_id: str = "cli_run",
        run_dir: Optional[Path] = None,
        stop_token: Optional[StopToken] = None,
    ) -> tuple[int, dict]:
        """Run astream_events and record tool calls + results."""
        step_count = 0
        tool_count = 0
        tool_ids: dict[str, int] = {}
        tool_args: dict[str, str] = {}
        in_reasoning = False
        stream_started = False
        event_count = 0
        meta = {"events": 0, "tool_calls": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "cache_read_tokens": 0,
                "input_tokens": 0, "cache_rate": 0, "cost": 0}

        async for event_type, data in runtime.astream_events(task, thread_id):
            if stop_token and stop_token.is_set:
                break

            if event_type == "token":
                if in_reasoning:
                    print("", flush=True)
                    in_reasoning = False
                token, full = data
                if not stream_started:
                    print("  ", end="", flush=True)
                    stream_started = True
                print(token, end="", flush=True)

            elif event_type == "reasoning":
                if not in_reasoning:
                    print("\n  🧠 ", end="", flush=True)
                    in_reasoning = True
                print(f"{data}", end="", flush=True)

            elif event_type == "tool_start":
                if in_reasoning:
                    print("", flush=True)
                    in_reasoning = False
                tool_name, tool_args_data = data[:2]
                call_id = data[2] if len(data) >= 3 else ""
                tool_count += 1
                if call_id:
                    tool_ids[call_id] = tool_count
                    args_str = ", ".join(f"{k}={v!r}" for k, v in (tool_args_data or {}).items())
                    tool_args[call_id] = args_str
                else:
                    args_str = ""
                print(f"\n\n  🔧 [{tool_count}] {tool_name}({args_str})", flush=True)

            elif event_type == "tool_result":
                tool_name, content = data[:2]
                call_id = data[2] if len(data) >= 3 else ""
                n = tool_ids.pop(call_id, tool_count) if call_id else tool_count
                args_str = tool_args.pop(call_id, "") if call_id else ""
                s = str(content)[:200].rstrip()
                print(f"\n  ✅ [{n}] {tool_name}({args_str})", flush=True)
                for line in s.splitlines():
                    print(f"     {line}", flush=True)
                if rec:
                    rec.record(ToolResult(
                        content=str(content),
                        tool=tool_name,
                        tool_call_id=call_id,
                        success=not str(content).startswith("Error"),
                    ))
                    event_count += 1
                meta["tool_calls"] += 1
                if run_dir:
                    meta["events"] = event_count
                    _write_status(run_dir, "running", meta)

            elif event_type == "llm_response":
                d = data
                step_count += 1
                meta["prompt_tokens"] += d.get("usage", {}).get("prompt_tokens", 0)
                meta["completion_tokens"] += d.get("usage", {}).get("completion_tokens", 0)
                meta["cache_read_tokens"] += d.get("usage", {}).get("cache_read_tokens", 0)
                meta["input_tokens"] += d.get("usage", {}).get("input_tokens", 0)
                meta["cache_rate"] = d.get("usage", {}).get("cache_rate", meta["cache_rate"])
                if rec:
                    rec.record(LLMResponse(
                        content=d.get("content", ""),
                        tool_calls=d.get("tool_calls", []),
                        usage=d.get("usage", {}),
                        model=d.get("model", ""),
                    ))
                    event_count += 1
                    if d.get("tool_calls"):
                        rec.flush()
                if run_dir:
                    meta["events"] = event_count
                    _write_status(run_dir, "running", meta)

            elif event_type == "reasoning_end":
                in_reasoning = False

            elif event_type == "stream_start":
                if not stream_started:
                    stream_started = True

        return step_count, meta

    # ── Run modes ─────────────────────────────────────────────────────

    def run(self, task: str, bg: bool = False,
            run_dir: Optional[Path] = None,
            events_path: Optional[Path] = None,
            runtime=None) -> RunResult:
        """Normal execution — create new run dir, record, finish."""
        if bg:
            return self._run_background(task)

        stop_token = StopToken()

        if events_path and run_dir:
            pass  # use provided paths (e.g. --record subprocess)
        else:
            run_dir = _new_run_dir()
            events_path = run_dir / "events.jsonl"
            _write_meta(run_dir, {"run_id": run_dir.name,
                                  "model": os.environ.get("MODEL_NAME", ""),
                                  "events": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                  "cache_read_tokens": 0, "input_tokens": 0,
                                  "cache_rate": 0, "tool_calls": 0})
        runtime = runtime or self.build_runtime()

        # Update model name from real LLM
        llm = getattr(runtime, "llm", None)
        real_model = getattr(llm, "model_name", "") if llm else ""
        if real_model:
            try:
                m = json.loads((run_dir / "meta.json").read_text())
                m["model"] = real_model
                (run_dir / "meta.json").write_text(json.dumps(m, ensure_ascii=False))
            except (json.JSONDecodeError, OSError):
                pass

        tee = Tee(run_dir / "run.log")
        print(f"  run:   {run_dir.name}", file=sys.__stdout__)
        print(f"  pid:   {os.getpid()}", file=sys.__stdout__)
        print(f"  jsonl: {events_path}", file=sys.__stdout__)
        print(f"  log:   {run_dir / 'run.log'}", file=sys.__stdout__)
        print(file=sys.__stdout__)

        with EventRecorder(str(events_path), flush_interval=5) as rec:
            sub = getattr(runtime, "subagent_runtime", None)
            if sub:
                sub.event_sink = lambda tid, d: rec.record_raw(d.get("type", "?"), d, thread_id=tid)
            old_stdout = sys.stdout
            sys.stdout = tee
            try:
                model = getattr(llm, "model_name", os.environ.get("MODEL_NAME", ""))
                rec.record(SessionInit(
                    system_prompt=getattr(runtime, "system_prompt", ""),
                    tools=[t.name for t in getattr(runtime, "tools", [])],
                    model=model,
                ))
                rec.record(UserMessage(content=task))
                print(f"  task:   {task}")
                print(f"  model:  {model}")
                _, meta = asyncio.run(self._record_stream(runtime, task, rec, run_dir=run_dir))
                rec.record(AgentDone(
                    events=meta["events"],
                    total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
                    tool_calls=meta["tool_calls"],
                ))
            finally:
                print()
                sys.stdout = old_stdout

        meta["events"] = _count_existing_lines(events_path)
        meta.update(_aggregate_usage(events_path))
        for k in ("step",):
            meta.pop(k, None)
        _write_status(run_dir, "done", meta)
        print(f"  done:  {rec.count} events recorded", file=sys.__stdout__)
        return RunResult(run_dir=run_dir, events=meta["events"],
                         tool_calls=meta["tool_calls"], status="done", meta=meta)

    def _run_background(self, task: str) -> RunResult:
        """Launch a background subprocess."""
        import subprocess
        run_dir = _new_run_dir()
        events_path = run_dir / "events.jsonl"
        proc = subprocess.Popen(
            [sys.executable, "-m", "ahr", "run", task, "--record", str(events_path), "--mode", self.mode],
            stdout=open(run_dir / "run.log", "w"), stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        _write_meta(run_dir, {"run_id": run_dir.name,
                              "model": os.environ.get("MODEL_NAME", ""),
                              "pid": proc.pid, "events": 0, "prompt_tokens": 0,
                              "completion_tokens": 0, "cache_read_tokens": 0,
                              "input_tokens": 0, "cache_rate": 0, "tool_calls": 0})
        print(f"[background] PID: {proc.pid}")
        print(f"  run:   {run_dir}")
        print(f"  log:   {run_dir / 'run.log'}")
        print(f"  jsonl: {events_path}")
        return RunResult(run_dir=run_dir, status="bg")

    def resume(self, events_path: Path, run_dir: Path, task: str = "") -> RunResult:
        """Resume execution — reconstruct state, let LLM re-evaluate.

        Unlike the old behavior, we do NOT auto-replay pending tool calls.
        If the user stopped the run, the pending calls likely represent a
        wrong trajectory. Instead we strip them and inject a system note
        so the LLM re-evaluates what to do next.
        """
        all_events = load_events(str(events_path))
        session = reconstruct_state(all_events)
        messages, state = session.messages, session.state
        pending_tc = session.pending_tool_calls

        # Strip pending tool_calls from the last AIMessage and inject a note
        if pending_tc:
            pending_summary = "; ".join(
                f"{tc['name']}({', '.join(f'{k}={v!r}' for k, v in tc.get('args', {}).items())})"
                for tc in pending_tc
            )
            print(f"  ⚠ {len(pending_tc)} pending tool call(s) discarded (user stopped): {pending_summary}")

            # Remove the last AIMessage's tool_calls that are pending
            for msg in reversed(messages):
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    msg.tool_calls = [
                        tc for tc in msg.tool_calls
                        if not any(ptc["id"] == tc.get("id") for ptc in pending_tc)
                    ]
                    break

            # Inject system note so LLM knows what happened
            from harness.core.types import SystemMessage
            messages.append(SystemMessage(
                content=f"[Resume] The previous run was stopped with {len(pending_tc)} pending tool call(s): {pending_summary}. "
                        f"These were NOT executed. Re-evaluate whether they are still needed, then proceed."
            ))

        runtime = self.build_runtime()
        thread_id = f"resume_{run_dir.name[:12]}"
        runtime._sessions[thread_id] = {"messages": messages, "state": state}
        print(f"  resume {run_dir.name}  step={state.get('step_count', 0)}  (continue)" if not task
              else f"  resume {run_dir.name}  step={state.get('step_count', 0)}  msg=\"{task}\"")

        tee = Tee(run_dir / "run.log", append=True)
        with EventRecorder(str(events_path), flush_interval=5) as rec:
            old_stdout = sys.stdout
            sys.stdout = tee
            try:
                if task:
                    rec.record(UserMessage(content=task))
                _, meta = asyncio.run(
                    self._record_stream(runtime, task or "continue", rec, thread_id, run_dir=run_dir)
                )
                rec.record(AgentDone(
                    events=meta["events"] + (1 if task else 0),
                    tool_calls=meta["tool_calls"],
                    total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
                ))
            finally:
                print()
                sys.stdout = old_stdout

        rec.flush()
        actual = _count_existing_lines(events_path)
        usage = _aggregate_usage(events_path)
        total_tc = usage["tool_calls"]
        _write_status(run_dir, "done", {"events": actual, "tool_calls": total_tc,
                       "prompt_tokens": usage["prompt_tokens"],
                       "completion_tokens": usage["completion_tokens"],
                       "cache_rate": usage["cache_rate"], "cost": usage["cost"]})
        print(f"  +{rec.count} events → {events_path}")
        return RunResult(run_dir=run_dir, events=actual,
                         tool_calls=total_tc, status="done", meta=meta)

    def fork(self, source_path: Path, at: str, task: str) -> RunResult:
        """Fork from a specific (thread_id, seq) into a new run."""
        events_path = _find_events(source_path)
        all_events = load_events(str(events_path))
        thread_id, seq_str = at.split(":")
        fork_seq = int(seq_str)
        session = reconstruct_state(all_events, thread_id=thread_id, up_to_seq=fork_seq)
        messages, state = session.messages, session.state

        new_dir = _new_run_dir()
        new_events = new_dir / "events.jsonl"
        _write_meta(new_dir, {
            "run_id": new_dir.name, "model": state.get("model", ""),
            "parent": source_path.name, "fork_at": {thread_id: fork_seq},
        })

        # Copy events up to fork point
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
            rec.record(UserMessage(content=task))
            _, meta = asyncio.run(self._record_stream(runtime, task, rec, "fork"))
            rec.record(AgentDone(
                events=meta["events"] + 1,
                tool_calls=meta["tool_calls"],
                total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
            ))
        actual = _count_existing_lines(new_events)
        _write_status(new_dir, "done", {"events": actual})
        print(f"  {rec.count} events → {new_events}")
        return RunResult(run_dir=new_dir, events=actual,
                         tool_calls=meta["tool_calls"], status="done", meta=meta)

    def replay(self, source_path: Path, up_to_seq: Optional[int] = None) -> RunResult:
        """Replay recorded events using MockChatModel."""
        from ahr.events.checkpoint import MockChatModel

        events_path = _find_events(Path(source_path))
        all_events = load_events(str(events_path))
        # Determine max seq per thread — find the actual events to replay
        thread_seqs: dict[str, int] = {}
        for e in all_events:
            tid = e.get("thread_id", "main")
            seq = e.get("seq", 0)
            thread_seqs[tid] = max(thread_seqs.get(tid, 0), seq)

        run_dir = events_path.parent
        total = 0
        lines = _count_existing_lines(events_path)
        print(f"  replay: {lines} events from {run_dir.name}")

        for tid, max_seq in sorted(thread_seqs.items()):
            mock = MockChatModel.from_events(all_events, thread_id=tid)
            runtime = self.build_runtime(mock_llm=mock)
            if up_to_seq:
                session = reconstruct_state(all_events, thread_id=tid, up_to_seq=up_to_seq)
            else:
                session = reconstruct_state(all_events, thread_id=tid)
            runtime._sessions[tid] = {"messages": session.messages, "state": session.state}
            count, _ = asyncio.run(self._record_stream(runtime, "", None, thread_id=tid))
            total += count

        print(f"  replayed {total} steps across {len(thread_seqs)} threads")
        return RunResult(run_dir=run_dir, status="replay_done", meta={"replayed_steps": total})


__all__ = ["AgentRunner", "RunResult", "_count_existing_lines", "_find_events", "_new_run_dir", "_write_meta", "_write_status"]
