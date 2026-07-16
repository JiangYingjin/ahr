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
            line = console.input("[bold]>[/bold] ").strip()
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
    response_text = ""
    raw_lines = 0

    def _md_lines(text: str) -> int:
        if not text.strip():
            return 0
        with console.capture() as cap:
            console.print(Markdown(text))
        r = cap.get().rstrip("\n")
        return r.count("\n") + 1 if r else 0

    def _rerender():
        nonlocal raw_lines
        if not response_text.strip():
            return
        new_lines = _md_lines(response_text)
        console.print(f"\033[{raw_lines}A\033[J", end="")
        console.print(Markdown(response_text))
        raw_lines = new_lines

    async def _stream():
        nonlocal in_reasoning, response_text, raw_lines
        async for event_type, data in agent.astream_events(task, thread_id):
            if event_type == "token":
                if in_reasoning:
                    console.print("\n")
                    raw_lines += 1
                    in_reasoning = False
                response_text += data[0]
                console.print(data[0], end="", highlight=False)
                if "\n" in data[0]:
                    _rerender()

            elif event_type == "reasoning":
                if not in_reasoning:
                    in_reasoning = True
                console.print(f"[dim]{data}[/dim]", end="", highlight=False)

            elif event_type == "tool_start":
                if in_reasoning:
                    console.print("\n")
                    raw_lines += 1
                    in_reasoning = False
                name, targs = data[0], data[1]
                args_str = ", ".join(f"{k}={v!r}" for k, v in (targs or {}).items())
                raw_lines += 2
                console.print(f"\n\n[cyan]-> {name}({args_str})[/cyan]")

            elif event_type == "tool_result":
                tool_name, content = data[0], data[1]
                raw_lines += 1
                console.print(f"\n[green]<- {tool_name}[/green]")
                for line in str(content)[:200].splitlines():
                    raw_lines += 1
                    console.print(f"     {line}")

            elif event_type in ("step_done", "done"):
                raw_lines += 1
                _rerender()
                break

    asyncio.run(_stream())
