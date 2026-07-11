"""ahr debug — runtime inspection commands."""

import os
import sys
import json
from argparse import Namespace

from ahr.factory import build_runtime


def cmd_debug(args: Namespace):
    runtime = build_runtime()

    if args.sub == "tools":
        _debug_tools(runtime)
    elif args.sub == "mcp":
        _debug_mcp(runtime)
    elif args.sub == "model":
        _debug_model(runtime)
    elif args.sub == "runtime":
        _debug_tools(runtime)
        _debug_mcp(runtime)
        _debug_model(runtime)
        _debug_versions()
    else:
        print("Usage: ahr debug {tools|mcp|model|runtime}")


def _debug_tools(runtime):
    print("── TOOLS ──────────────────────────────────────")
    executor = getattr(runtime, "tool_executor", None)
    if not executor or not hasattr(executor, "_tools"):
        print("  (no tool executor)")
        return
    tools = getattr(executor, "_tools", {})
    if not tools:
        print("  (no tools registered)")
        return
    for name, tool in sorted(tools.items()):
        desc = getattr(tool, "description", "")[:80]
        schema = _get_tool_schema(tool)
        print(f"\n  {name}")
        if desc:
            print(f"    description: {desc}")
        if schema:
            _print_schema(schema, indent=4)


def _debug_mcp(runtime):
    print("\n── MCP ───────────────────────────────────────")
    mcp_config = os.environ.get("MCP_CONFIG_PATH", "")
    if mcp_config:
        print(f"  config: {mcp_config}")
    else:
        default = os.path.expanduser("~/.config/agent-harness/mcp.json")
        local = "mcp-config.json"
        found = next((p for p in [default, local] if os.path.exists(p)), None)
        print(f"  config: {found or '(not found)'}" if found else "  config: (not set)")

    sub = getattr(runtime, "subagent_runtime", None)
    if sub and hasattr(sub, "tool_executor"):
        tools = getattr(sub.tool_executor, "_tools", {})
        mcp_tools = [n for n in tools if "search" in n.lower() or "fetch" in n.lower() or "mcp" in n.lower()]
        if mcp_tools:
            print(f"\n  MCP-discovered tools ({len(mcp_tools)}):")
            for name in mcp_tools:
                print(f"    - {name}")
    print()


def _debug_model(runtime):
    print("── MODEL ──────────────────────────────────────")
    llm = getattr(runtime, "llm", None)
    if llm:
        model = getattr(llm, "model", "") or getattr(llm, "model_name", "?")
        base = getattr(llm, "base_url", "") or os.environ.get("OPENAI_API_BASE", "?")
        key = os.environ.get("OPENAI_API_KEY", "")[:8] + "..." if os.environ.get("OPENAI_API_KEY") else "(not set)"
        print(f"  model:      {model}")
        print(f"  base_url:   {base}")
        print(f"  api_key:    {key}")
    else:
        print("  (no LLM configured)")


def _debug_versions():
    print("── VERSIONS ───────────────────────────────────")
    try:
        import platform; print(f"  python:     {platform.python_version()}")
    except: pass
    for mod in ["httpx", "mcp", "textual"]:
        try:
            m = __import__(mod)
            v = getattr(m, "__version__", "?")
            print(f"  {mod}:       {v}")
        except: pass


def _get_tool_schema(tool) -> dict | None:
    if hasattr(tool, "to_openai_spec"):
        return tool.to_openai_spec().get("function", {}).get("parameters")
    if hasattr(tool, "args_schema"):
        try:
            s = tool.args_schema.schema()
            return {"properties": s.get("properties", {}), "required": s.get("required", [])}
        except: pass
    return None


def _print_schema(schema: dict, indent: int = 2):
    prefix = " " * indent
    props = schema.get("properties", {})
    required = schema.get("required", [])
    if props:
        print(f"{prefix}parameters:")
        for name, info in props.items():
            t = info.get("type", "any")
            req = " (required)" if name in required else ""
            desc = info.get("description", "")
            print(f"{prefix}  - {name}: {t}{req}")
            if desc:
                print(f"{prefix}    {desc[:100]}")
