"""ahr memory — 文件式记忆的增删查与手动提取。"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from runtime.events.store import resolve_run_dir
from runtime.memory.extract import extract_from_run
from runtime.memory.store import (
    MemoryEntry, abstract, add_entry, get_entry, list_entries, remove_entry, to_dict,
)


def _events_path(run: str) -> Path:
    direct = Path(run)
    if direct.is_file():
        return direct
    run_dir = resolve_run_dir(run)
    if run_dir is None:
        raise FileNotFoundError(f"run not found: {run}")
    path = run_dir / "events.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"events.jsonl not found in {run_dir}")
    return path


def cmd_memory(args: Namespace) -> None:
    sub = getattr(args, "memory_command", None)
    domain = getattr(args, "domain", "general")

    if sub == "add":
        entry = MemoryEntry(
            name=args.name,
            description=args.description,
            body=args.body,
            domain=domain,
            confidence=args.confidence,
        )
        path = add_entry(entry)
        print(f"memory: {path}")
        return

    if sub == "ls":
        entries = list_entries(domain)
        if not entries:
            print(f"domain '{domain}' 暂无记忆")
            return
        for e in entries:
            print(f"- [{e.confidence}] {e.name}: {e.description}")
        return

    if sub == "show":
        entry = get_entry(args.name, domain)
        if entry is None:
            print(f"memory '{args.name}' not found in domain '{domain}'")
            return
        print(json.dumps(to_dict(entry), ensure_ascii=False, indent=2))
        return

    if sub == "rm":
        print("removed" if remove_entry(args.name, domain) else "not found")
        return

    if sub == "abstract":
        print(abstract(domain))
        return

    if sub == "extract":
        entries = extract_from_run(str(_events_path(args.run)), domain=domain)
        if not entries:
            print("没有提取到显式偏好（只识别 记住/以后/偏好/不要/一律 等表述）")
            return
        for e in entries:
            print(f"+ {e.name}: {e.description}")
        return

    print("用法: ahr memory {add|ls|show|rm|abstract|extract} ...")