#!/usr/bin/env python3
"""Run benchmark with and without optimizations, then compare."""

import asyncio
import json
import time
import os

from harness.llm import get_llm
from harness.core.agent import AgentRuntime
from harness.tools.builtin.file_ops import read_file, write_file, list_directory
from harness.tools.builtin.code_exec import run_python
from harness.tools.registry import ToolRegistry
from harness.eval.runner import EvalRunner
from harness.eval.test_suite import create_full_test_suite
from harness.context.manager import ContextManager


async def run_benchmark(mode: str) -> dict:
    registry = ToolRegistry()
    registry.register_all([read_file, write_file, list_directory, run_python])

    llm = get_llm()

    if mode == "optimized":
        ctx = ContextManager()
        runtime = AgentRuntime(tools=registry.list_tools(), llm=llm, context_manager=ctx)
    else:
        runtime = AgentRuntime(tools=registry.list_tools(), llm=llm)

    suite = create_full_test_suite()
    runner = EvalRunner(runtime, suite)
    results = await runner.run_suite()

    results["mode"] = mode
    os.makedirs("results", exist_ok=True)
    with open(f"results/{mode}_{int(time.time())}.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def compare(baseline: dict, current: dict):
    print("=" * 60)
    print(f"  Baseline ({baseline.get('mode', '?')})  vs  Optimized ({current.get('mode', '?')})")
    print("=" * 60)

    metrics = [
        ("completion_rate", "Task Completion Rate", "%"),
        ("avg_latency_ms", "Avg Latency", "ms"),
        ("p95_latency_ms", "P95 Latency", "ms"),
        ("avg_steps", "Avg Steps", ""),
        ("total_tokens", "Total Tokens", ""),
    ]

    for key, label, unit in metrics:
        b = baseline.get(key, 0)
        c = current.get(key, 0)
        diff = c - b
        pct = (diff / b * 100) if b else 0
        arrow = "▲" if diff > 0 and key != "completion_rate" else "▼" if diff < 0 else "—"
        print(f"  {label:20s}: {b:>8.1f}{unit}  →  {c:>8.1f}{unit}  {arrow} {pct:+.1f}%")

    b_bad = len(baseline.get("bad_cases", []))
    c_bad = len(current.get("bad_cases", []))
    print(f"  Bad Cases           : {b_bad:>8}  →  {c_bad:>8}  {'▲' if c_bad > b_bad else '▼'}")
    print("=" * 60)


async def main():
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"

    if mode == "compare":
        bl = sorted([f for f in os.listdir("results") if f.startswith("baseline_")])
        cu = sorted([f for f in os.listdir("results") if f.startswith("optimized_")])
        if not bl or not cu:
            print("Need both baseline_* and optimized_* results. Run both modes first.")
            return
        with open(f"results/{bl[-1]}") as f:
            baseline = json.load(f)
        with open(f"results/{cu[-1]}") as f:
            current = json.load(f)
        print(f"\nBaseline ({len(baseline.get('bad_cases',[]))} bad, {baseline.get('total',0)} cases)")
        print(f"Optimized ({len(current.get('bad_cases',[]))} bad, {current.get('total',0)} cases)")
        compare(baseline, current)
        return

    print(f"Running benchmark in mode: {mode}")
    results = await run_benchmark(mode)


if __name__ == "__main__":
    asyncio.run(main())
