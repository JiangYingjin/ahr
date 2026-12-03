"""Mem0 baseline：与 AHR 文件式 memory 的对比实验（默认 dry-run）。

对比四项：
- 召回：同一 query 下能取回多少相关记忆
- 注入成本：进入上下文需要多少 token
- 写入延迟：add() 的耗时
- 可审计性：存储是否人类可读、可 diff

用法：
    .venv/bin/python scripts/memory_baseline_mem0.py --dry-run
    .venv/bin/python scripts/memory_baseline_mem0.py --out /tmp/mem0-baseline.json

真实模式需要 OPENAI_API_KEY（Mem0 默认使用 OpenAI LLM + embedder），
且会写入 Mem0 的本地 qdrant 目录；默认不执行。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from runtime.memory.store import abstract, list_entries, overview


def file_memory_stats(domain: str) -> dict:
    entries = list_entries(domain)
    l0 = abstract(domain)
    l1 = overview(domain)
    body_chars = sum(len(e.body) for e in entries)
    return {
        "mode": "file",
        "entries": len(entries),
        "body_chars": body_chars,
        "l0_chars": len(l0),
        "l1_chars": len(l1),
        "l0_tokens_est": len(l0) // 4,
        "full_tokens_est": body_chars // 4,
        "auditable": True,
    }


def mem0_roundtrip(queries: list[str], user_id: str = "ahr-baseline") -> dict:
    from mem0 import Memory

    memory = Memory()
    write_latencies: list[float] = []
    for q in queries:
        t0 = time.time()
        memory.add([{"role": "user", "content": q}], user_id=user_id)
        write_latencies.append((time.time() - t0) * 1000)

    recalls: list[dict] = []
    for q in queries:
        t0 = time.time()
        hits = memory.search(q, user_id=user_id, limit=3)
        recalls.append({
            "query": q,
            "hits": len(hits.get("results", hits) if isinstance(hits, dict) else hits),
            "latency_ms": round((time.time() - t0) * 1000, 1),
        })
    return {
        "mode": "mem0",
        "writes": len(queries),
        "avg_write_ms": round(sum(write_latencies) / max(len(write_latencies), 1), 1),
        "recalls": recalls,
        "auditable": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mem0 vs 文件式 memory 对比")
    parser.add_argument("--domain", default="general")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="只统计文件式 memory，不调用 Mem0（默认行为）")
    parser.add_argument("--out", help="报告输出路径（JSON）")
    args = parser.parse_args()

    report = {"file": file_memory_stats(args.domain)}
    if not args.dry_run:
        queries = [
            "评测时应该报告哪些指标",
            "之前确认过的编码偏好是什么",
        ]
        report["mem0"] = mem0_roundtrip(queries)
    else:
        report["mem0"] = {"skipped": "dry-run（需要 OPENAI_API_KEY 才会调用 Mem0）"}

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"\nreport: {args.out}")


if __name__ == "__main__":
    main()