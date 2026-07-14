"""ahr 交互式 REPL — 类似 miniClaudeCode，仅 60 行。

命令：
  /mode [yolo|plan|ask]  切换执行模式
  /tools                  列出可用工具
  /help                   显示帮助
  /quit                   退出"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BANNER = r"""
  ╔══════════════════════════════════╗
  ║  AHR  Agent Harness Runtime     ║
  ║  Interactive REPL               ║
  ╚══════════════════════════════════╝
  Commands:
    /tools   — list all tools
    /mode    — show/change mode (yolo|plan|ask)
    /help    — show this help
    /quit    — exit
"""

CONFIG_PATH = Path.home() / ".config" / "ahr" / "config.json"


def _current_mode() -> str:
    try:
        import json
        cfg = json.loads(CONFIG_PATH.read_text())
        return cfg.get("default_mode", "yolo")
    except Exception:
        return "yolo"


def _set_mode(mode: str):
    import json
    cfg = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    cfg["default_mode"] = mode
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def run(prompt: str, mode: str) -> int:
    """Run ahr with streaming output."""
    cmd = ["ahr", "run", prompt, "--mode", mode]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    proc.wait()
    return proc.returncode


def repl():
    print(BANNER)
    mode = _current_mode()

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
                subprocess.run(["ahr", "debug", "tools"])
                continue
            elif cmd == "/mode":
                parts = line.split()
                if len(parts) > 1 and parts[1] in ("yolo", "plan", "ask"):
                    mode = parts[1]
                    _set_mode(mode)
                    print(f"Mode → {mode}")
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
            run(line, mode)
        except KeyboardInterrupt:
            print("\n(interrupted)")
        except Exception as exc:
            print(f"\nError: {exc}")
