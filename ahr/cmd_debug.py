"""ahr debug — 运行时检查命令。"""

import json
import os
import sys
from argparse import Namespace
from pathlib import Path

from ahr.factory import build_runtime

CONFIG_DIR = Path.home() / ".config" / "ahr"


def _debug_config():
    print("── Config ─────────────────────────────────────")
    for name in ("config.json", "mcp.json"):
        p = CONFIG_DIR / name
        if p.exists():
            try:
                data = json.loads(p.read_text())
                print(f"  ✅ {name}")
                for k, v in data.items():
                    if not k.startswith("_"):
                        print(f"    {k}: {v}")
            except (json.JSONDecodeError, OSError) as e:
                print(f"  ⚠  {name}: parse error — {e}")
        else:
            print(f"  ❌ {name} (not found)")
    print()


def cmd_debug(args: Namespace):
    runtime = build_runtime()
    if args.sub == "tools":
        _debug_tools(runtime)
    elif args.sub == "mcp":
        _debug_mcp(runtime)
    elif args.sub == "config":
        _debug_config()
    elif args.sub == "model":
        _debug_model(runtime)
    elif args.sub == "runtime":
        _debug_tools(runtime); _debug_mcp(runtime); _debug_model(runtime); _debug_versions()
    else:
        print("Usage: ahr debug {tools|mcp|model|runtime}")


def _debug_tools(runtime):
    print("── TOOLS ──────────────────────────────────────")
    exe = getattr(runtime, "tool_executor", None)
    if not exe or not hasattr(exe, "_tools"):
        print("  (no tool executor)"); return
    for name, tool in sorted(getattr(exe, "_tools", {}).items()):
        desc = (getattr(tool, "description", "") or "").split("\n")[0][:120]
        print(f"\n  {name}")
        if desc:
            print(f"    {desc}")
        schema = _get_schema(tool)
        if schema:
            _print_schema(schema, indent=4)


def _debug_mcp(runtime):
    print("\n── MCP ───────────────────────────────────────")
    cfg = os.environ.get("MCP_CONFIG_PATH", "")
    if cfg:
        print(f"  config: {cfg}")
    else:
        found = next((p for p in [str(Path.home() / ".config/ahr/mcp.json"), "mcp-config.json"] if Path(p).exists()), None)
        print(f"  config: {found}" if found else "  config: (not set)")
    sub = getattr(runtime, "subagent_runtime", None)
    if sub and hasattr(sub, "tool_executor"):
        mcp_tools = [n for n in getattr(sub.tool_executor, "_tools", {}) if any(k in n.lower() for k in ("search", "fetch", "mcp"))]
        if mcp_tools:
            print(f"\n  MCP-discovered tools ({len(mcp_tools)}):")
            for n in mcp_tools:
                print(f"    - {n}")
    print()


def _debug_model(runtime):
    print("── MODEL ──────────────────────────────────────")
    llm = getattr(runtime, "llm", None)
    if llm:
        key = os.environ.get("OPENAI_API_KEY", "")
        print(f"  model:      {getattr(llm, 'model_name', '?')}")
        print(f"  base_url:   {getattr(llm, 'base_url', None)}")
        print(f"  api_key:    {key[:8]}..." if key else "  api_key:    (not set)")
    else:
        print("  (no LLM configured)")


def _debug_versions():
    print("── VERSIONS ───────────────────────────────────")
    try:
        import platform; print(f"  python:     {platform.python_version()}")
    except Exception:
        pass
    for mod in ["httpx", "mcp"]:
        try:
            m = __import__(mod)
            print(f"  {mod}:       {getattr(m, '__version__', '?')}")
        except Exception:
            pass


def _get_schema(tool) -> dict | None:
    if hasattr(tool, "to_openai_spec"):
        return tool.to_openai_spec().get("function", {}).get("parameters")
    if hasattr(tool, "args_schema"):
        try:
            s = tool.args_schema.schema()
            return {"properties": s.get("properties", {}), "required": s.get("required", [])}
        except Exception:
            pass
    return None


def _print_schema(schema: dict, indent: int = 2):
    pfx = " " * indent
    for name, info in schema.get("properties", {}).items():
        req = " (required)" if name in schema.get("required", []) else ""
        desc = info.get("description", "")
        extra = f"  · {desc[:80]}" if desc else ""
        print(f"{pfx}  {name}: {info.get('type', 'any')}{req}{extra}")
