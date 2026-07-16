"""ahr debug — 运行时检查命令。"""

import asyncio
import json
import os
import time
from argparse import Namespace
from pathlib import Path

from ahr.factory import build_runtime
from runtime.tools.mcp_client import (
    resolve_mcp_config,
    register_servers,
    MCPClientManager,
    MCPClientManager,
)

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
        _debug_mcp()
    elif args.sub == "config":
        _debug_config()
    elif args.sub == "model":
        _debug_model(runtime)
    elif args.sub == "runtime":
        _debug_tools(runtime); _debug_mcp(); _debug_model(runtime); _debug_versions()
    else:
        print("Usage: ahr debug {tools|mcp|model|runtime}")


def _debug_tools(runtime):
    print("── TOOLS ──────────────────────────────────────")
    raw_tools = getattr(runtime, "tools", None)
    if not raw_tools:
        print("  (no tools)")
        print()
        return
    for t in raw_tools:
        name = t.name if hasattr(t, "name") else str(t)
        desc = (getattr(t, "description", "") or "").split("\n")[0][:120]
        print(f"\n  {name}")
        if desc:
            print(f"    {desc}")
    print()


def _dump_tools(label: str, schemas: list):
    """Print a list of MCPToolSchema or dict tools."""
    print(f"  {label}  ({len(schemas)} tools)")
    for s in schemas:
        name = s.name if hasattr(s, "name") else s.get("name", "?")
        print(f"    - {name}")


def _show_cached_or_sync():
    """显示缓存（优先）或同步拉取（缓存过期/不存在时）。"""
    cache_dir = Path.home() / ".cache" / "ahr"
    cache_files = sorted(cache_dir.glob("mcp_*_tools.json"))
    cached_data = None

    for f in cache_files:
        try:
            if f.stat().st_size == 0:
                continue
            d = json.loads(f.read_text())
            if time.time() - d.get("ts", 0) <= 604800:
                cached_data = d
                break
            print(f"  cache:  {f.name} (expired {(time.time()-d['ts'])/3600:.0f}h ago)")
            cached_data = d
            break
        except (json.JSONDecodeError, OSError):
            continue

    if cached_data and time.time() - cached_data.get("ts", 0) <= 604800:
        _dump_tools("cache:", cached_data["tools"])
        return

    servers = resolve_mcp_config()
    if not servers:
        return

    print(f"  cache:  {'expired, fetching latest...' if cached_data else '(none), fetching...'}")
    mcp = MCPClientManager()
    register_servers(mcp, servers)
    try:
        schemas = asyncio.run(asyncio.wait_for(mcp.sync_init(), timeout=15))
        _dump_tools("live:", schemas)
    except Exception as e:
        print(f"  fetch failed: {e}")
        if cached_data:
            print("  (using expired cache as fallback)")
            _dump_tools("cache (stale):", cached_data["tools"])


def _debug_mcp():
    print("\n── MCP ───────────────────────────────────────")
    cfg_path = os.environ.get("MCP_CONFIG_PATH", "")
    if not cfg_path:
        cfg_path = next(
            (str(p) for p in (Path.home() / ".config/ahr/mcp.json", Path("mcp-config.json")) if p.exists()),
            None,
        )
    print(f"  config: {cfg_path}" if cfg_path else "  config: (not set)")
    if cfg_path:
        _show_cached_or_sync()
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
    for mod in ("httpx", "mcp"):
        try:
            m = __import__(mod)
            print(f"  {mod}:       {getattr(m, '__version__', '?')}")
        except Exception:
            pass
