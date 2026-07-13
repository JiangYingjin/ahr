"""ahr debug — 运行时检查命令。"""

import os
import sys
import json
from argparse import Namespace
from pathlib import Path

from ahr.factory import build_runtime


CONFIG_DIR = Path.home() / ".config" / "ahr"


def _debug_config():
    """打印配置文件状态。"""
    print("── Config ─────────────────────────────────────")
    for name in ("config.json", "mcp.json"):
        p = CONFIG_DIR / name
        if p.exists():
            try:
                data = json.loads(p.read_text())
                print(f"  ✅ {name}")
                if data:
                    for k, v in data.items():
                        if k.startswith("_"):
                            continue
                        print(f"    {k}: {v}")
            except (json.JSONDecodeError, OSError) as e:
                print(f"  ⚠  {name}: parse error — {e}")
        else:
            print(f"  ❌ {name} (not found)")
    print()


def cmd_debug(args: Namespace):
    """调试入口：根据子命令分派到对应的检查函数。"""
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
        _debug_tools(runtime)
        _debug_mcp(runtime)
        _debug_model(runtime)
        _debug_versions()
    else:
        print("Usage: ahr debug {tools|mcp|model|runtime}")


def _debug_tools(runtime):
    """打印已注册的工具及其描述和参数模式。"""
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
        desc = (getattr(tool, "description", "") or "").split("\n")[0][:120]
        schema = _get_tool_schema(tool)
        print(f"\n  {name}")
        if desc:
            print(f"    {desc}")
        if schema:
            _print_schema(schema, indent=4)


def _debug_mcp(runtime):
    """打印 MCP 配置和已发现的 MCP 工具。"""
    print("\n── MCP ───────────────────────────────────────")
    mcp_config = os.environ.get("MCP_CONFIG_PATH", "")
    if mcp_config:
        print(f"  config: {mcp_config}")
    else:
        default = os.path.expanduser("~/.config/ahr/mcp.json")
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
    """打印 LLM 模型配置（model、base_url、api_key）。"""
    print("── MODEL ──────────────────────────────────────")
    llm = getattr(runtime, "llm", None)
    if llm:
        model = getattr(llm, "model_name", "?")
        base = getattr(llm, "base_url", None)
        key = os.environ.get("OPENAI_API_KEY", "")[:8] + "..." if os.environ.get("OPENAI_API_KEY") else "(not set)"
        print(f"  model:      {model}")
        print(f"  base_url:   {base}")
        print(f"  api_key:    {key}")
    else:
        print("  (no LLM configured)")


def _debug_versions():
    """打印 Python 及关键库的版本号。"""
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
    """从工具对象提取 JSON Schema 参数定义。"""
    if hasattr(tool, "to_openai_spec"):
        return tool.to_openai_spec().get("function", {}).get("parameters")
    if hasattr(tool, "args_schema"):
        try:
            s = tool.args_schema.schema()
            return {"properties": s.get("properties", {}), "required": s.get("required", [])}
        except: pass
    return None


def _print_schema(schema: dict, indent: int = 2):
    """格式化打印 JSON Schema 的属性列表。"""
    prefix = " " * indent
    props = schema.get("properties", {})
    required = schema.get("required", [])
    if props:
        for name, info in props.items():
            t = info.get("type", "any")
            req = "✓" if name in required else " "
            desc = info.get("description", "")
            extra = f"  · {desc[:80]}" if desc else ""
            print(f"{prefix}  {name}: {t}{'  (required)' if name in required else ''}{extra}")
