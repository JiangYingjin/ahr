"""ahr 交互式 REPL — 进程内 Agent 同 thread_id 多轮对话。

命令：
  /mode [yolo|plan|ask]  切换执行模式
  /tools                  列出可用工具
  /help                   显示帮助
  /quit                   退出"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from runtime.factory import build_runtime
from runtime.settings import settings
from runtime.core.types import CONTENT, REASONING, TOOL_START, TOOL_RESULT, TURN_DONE, DONE

console = Console()
CONFIG_PATH: Path = settings.config_path

BANNER = Panel.fit(
    "AHR (Agent Harness Runtime)  REPL",
    subtitle="/help for commands",
)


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
    console.print()
    console.print(BANNER)
    console.print()
    mode = _current_mode()

    agent = build_runtime(mode=mode)
    thread_id = "main"

    while True:
        try:
            line = input("\001\033[1;36m\002>\001\033[0m\002 ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye!")
            break

        if not line:
            continue

        if line.startswith("/"):
            cmd = line.lower().split()[0]
            if cmd in ("/quit", "/exit", "/q"):
                console.print("Goodbye!")
                break
            elif cmd == "/tools":
                console.print()
                for t in agent.tools:
                    console.print(f"  [cyan]{t.name}[/cyan]: {t.description}")
                continue
            elif cmd == "/mode":
                parts = line.split()
                if len(parts) > 1 and parts[1] in ("yolo", "plan", "ask"):
                    mode = parts[1]
                    _set_mode(mode)
                    console.print(f"Mode -> [bold]{mode}[/bold]")
                else:
                    console.print(f"Current mode: [bold]{mode}[/bold]")
                    console.print("Usage: /mode [yolo|plan|ask]")
                continue
            elif cmd == "/help":
                console.print(BANNER)
                continue
            else:
                console.print(f"Unknown: {cmd}. Type /help")
                continue

        console.print()
        try:
            _run_interactive(agent, line, thread_id)
        except KeyboardInterrupt:
            console.print("\n[yellow](interrupted)[/yellow]")
        except Exception as exc:
            console.print(f"\n[red]Error:[/red] {exc}")
        console.print()


def _run_interactive(agent, task: str, thread_id: str):
    in_reasoning = False
    cursor_saved = False
    response_text = ""

    def _save():
        nonlocal cursor_saved
        if not cursor_saved:
            console.file.write("\0337")
            console.file.flush()
            cursor_saved = True

    async def _stream():
        nonlocal in_reasoning, cursor_saved, response_text
        async for ev in agent.astream_events(task, thread_id):
            if ev.type == CONTENT:
                if in_reasoning:
                    console.print("\n")
                    in_reasoning = False
                _save()
                response_text += ev.data[0]
                console.print(ev.data[0], end="", highlight=False)

            elif ev.type == REASONING:
                if not in_reasoning:
                    in_reasoning = True
                console.print(f"[dim]{ev.data}[/dim]", end="", highlight=False)

            elif ev.type == TOOL_START:
                if in_reasoning:
                    console.print("\n")
                    in_reasoning = False
                    nl = ""
                else:
                    nl = "\n"
                name, targs = ev.data[0], ev.data[1]
                args_str = ", ".join(f"{k}={v!r}" for k, v in (targs or {}).items())
                console.print(f"{nl}[cyan]-> {name}({args_str})[/cyan]")

            elif ev.type == TOOL_RESULT:
                tool_name, content = ev.data[0], ev.data[1]
                console.print(f"\n[green]<- {tool_name}[/green]")
                for line in str(content)[:200].splitlines():
                    console.print(f"     {line}")
                console.print()

            elif ev.type in (TURN_DONE, DONE):
                if cursor_saved and response_text.strip():
                    console.file.write("\0338\033[J")
                    console.file.flush()
                    console.print(Markdown(response_text))
                break

    try:
        asyncio.run(_stream())
    except Exception:
        if cursor_saved:
            console.file.write("\0338\033[J")
            console.file.flush()
        raise
