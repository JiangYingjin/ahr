"""ahr debug — 运行时检查命令。"""

import json
import os
import time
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
    # 优先从 Agent.tools 原始列表展示
    raw_tools = getattr(runtime, "tools", None)
    if raw_tools:
        for t in raw_tools:
            name = t.name if hasattr(t, "name") else str(t)
            desc = (getattr(t, "description", "") or "").split("\n")[0][:120]
            print(f"\n  {name}")
            if desc:
                print(f"    {desc}")
    else:
        print("  (no tools)")
    print()


def _debug_mcp():
    print("\n── MCP ───────────────────────────────────────")
    cfg_path = os.environ.get("MCP_CONFIG_PATH", "")
    if not cfg_path:
        cfg_path = next((p for p in [str(Path.home() / ".config/ahr/mcp.json"), "mcp-config.json"] if Path(p).exists()), None)
    print(f"  config: {cfg_path}" if cfg_path else "  config: (not set)")
    if not cfg_path:
        print()
        return

    cache_dir = Path.home() / ".cache" / "ahr"
    cache_files = sorted(cache_dir.glob("mcp_*_tools.json"))

    def _show_cache(label: str, tools: list[dict]):
        print(f"  {label}  ({len(tools)} tools)")
        for t in tools:
            print(f"    - {t['name']}")

    # 尝试读磁盘缓存
    cached_data = None
    for f in cache_files:
        try:
            if f.stat().st_size == 0:
                continue
            d = json.loads(f.read_text())
            cache_age = time.time() - d.get("ts", 0)
            if cache_age <= 604800:
                cached_data = d
                break
            else:
                print(f"  cache:  {f.name} (expired {cache_age/3600:.0f}h ago)")
                cached_data = d  # 仍可用作 fallback
                break
        except (json.JSONDecodeError, OSError):
            continue

    # 缓存有效 → 直接打印
    if cached_data and time.time() - cached_data.get("ts", 0) <= 604800:
        _show_cache("cache:", cached_data["tools"])
        print()
        return

    # 缓存无效/不存在 → 同步拉取（debug 命令可以阻塞）
    import asyncio
    from runtime.tools.mcp_client import MCPClientManager, MCPToolSchema

    try:
        cfg = json.loads(open(cfg_path).read())
        servers = cfg.get("mcp", cfg)
    except Exception:
        print("  (config parse error)")
        print()
        return

    if cached_data:
        print("  cache:  expired, fetching latest...")
    else:
        print("  cache:  (none), fetching...")

    mcp = MCPClientManager()
    for name, opts in servers.items():
        if opts.get("type") == "stdio":
            mcp.add_server(name, transport="stdio", command=opts["command"], args=opts.get("args", []))
        else:
            mcp.add_server(name, transport="http", url=opts.get("url", ""), api_key=opts.get("api_key", ""))

    try:
        schemas = asyncio.run(asyncio.wait_for(mcp._init_async(), timeout=15))
        tools_out = [{"name": s.name, "description": s.description[:80] if s.description else ""} for s in schemas]
        _show_cache("live:", tools_out)
    except Exception as e:
        print(f"  fetch failed: {e}")
        if cached_data:
            print("  (using expired cache as fallback)")
            _show_cache("cache (stale):", cached_data["tools"])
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
