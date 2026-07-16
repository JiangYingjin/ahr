"""ahr 交互式 REPL — 多轮对话支持，进程内 Agent 同 thread_id 循环。

输入多条消息，Agent 在同一个会话上下文中连续作答。
命令：
  /mode [yolo|plan|ask]  切换执行模式
  /tools                  列出可用工具
  /help                   显示帮助
  /quit                   退出"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from runtime.factory import build_runtime
from runtime.settings import settings

BANNER = r"""
  ╔══════════════════════════════════╗
  ║  AHR  Agent Harness Runtime     ║
  ║  Multi-turn Interactive REPL    ║
  ╚══════════════════════════════════╝
  Commands:
    /tools   — list all tools
    /mode    — show/change mode (yolo|plan|ask)
    /help    — show this help
    /quit    — exit
"""

CONFIG_PATH: Path = settings.config_path


def _current_mode() -> str:
    try:
        cfg = json.loads(CONFIG_PATH.read_text())
        return cfg.get("default_mode", "yolo")
    except Exception:
        return "yolo"


def _set_mode(mode: str):
    cfg = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    cfg["default_mode"] = mode
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def repl():
    print(BANNER)
    mode = _current_mode()

    agent = build_runtime(mode=mode)
    thread_id = "main"

    while True:
        try:
            line = input(f"\n[{mode}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not line:
            continue

        if line.startswith("/"):
            cmd = line.lower().split()[0]
            if cmd in ("/quit", "/exit", "/q"):
                print("Goodbye!")
                break
            elif cmd == "/tools":
                print()
                for t in agent.tools:
                    print(f"  {t.name}: {t.description}")
                continue
            elif cmd == "/mode":
                parts = line.split()
                if len(parts) > 1 and parts[1] in ("yolo", "plan", "ask"):
                    mode = parts[1]
                    _set_mode(mode)
                    print(f"Mode -> {mode}")
                else:
                    print(f"Current mode: {mode}")
                    print("Usage: /mode [yolo|plan|ask]")
                continue
            elif cmd == "/help":
                print(BANNER)
                continue
            else:
                print(f"Unknown: {cmd}. Type /help")
                continue

        print()
        try:
            _run_interactive(agent, line, thread_id)
        except KeyboardInterrupt:
            print("\n(interrupted)")
        except Exception as exc:
            print(f"\nError: {exc}")


def _run_interactive(agent, task: str, thread_id: str):
    """进程内运行 Agent，同 thread_id 保持上下文。"""
    in_reasoning = False
    stream_started = False

    async def _stream():
        nonlocal in_reasoning, stream_started
        async for event_type, data in agent.astream_events(task, thread_id):
            if event_type == "token":
                if in_reasoning:
                    print("", flush=True)
                    in_reasoning = False
                if not stream_started:
                    print("  ", end="", flush=True)
                    stream_started = True
                print(data[0], end="", flush=True)

            elif event_type == "reasoning":
                if not in_reasoning:
                    print("\n  --- ", end="", flush=True)
                    in_reasoning = True
                print(data, end="", flush=True)

            elif event_type == "tool_start":
                if in_reasoning:
                    print("", flush=True)
                    in_reasoning = False
                name, targs = data[0], data[1]
                args_str = ", ".join(f"{k}={v!r}" for k, v in (targs or {}).items())
                print(f"\n\n  -> {name}({args_str})", flush=True)

            elif event_type == "tool_result":
                tool_name, content = data[0], data[1]
                print(f"\n  <- {tool_name}", flush=True)
                for line in str(content)[:200].splitlines():
                    print(f"     {line}", flush=True)

            elif event_type in ("agent_done", "done"):
                print()
                break

    asyncio.run(_stream())
