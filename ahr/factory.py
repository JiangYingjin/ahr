"""运行时构建器 — 带缓存和延迟导入的 Agent 构造。"""

import functools
import hashlib
import json
import os
import sys
from pathlib import Path


CACHE_DIR = Path(os.environ.get("AHR_CACHE_DIR", str(Path.home() / ".cache" / "ahr")))
"""缓存目录，默认 ~/.cache/ahr，可通过 AHR_CACHE_DIR 环境变量覆盖。"""


def _modules_warmed() -> bool:
    """检查必需的模块是否已导入（预热检测）。"""
    required = {"httpx", "harness"}
    return all(m in sys.modules for m in required)


def _load_config() -> dict:
    """加载 ~/.config/ahr/config.json。文件缺失或无效时返回空字典。"""
    path = Path.home() / ".config" / "ahr" / "config.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _filter_tools(tools: list) -> list:
    """根据配置文件或 AHR_DISABLE_TOOLS 环境变量过滤工具列表。"""
    disabled = _load_config().get("disabled_tools", [])
    env_disabled = os.environ.get("AHR_DISABLE_TOOLS", "").split(",")
    env_disabled = [d.strip() for d in env_disabled if d.strip()]
    disabled.extend(env_disabled)
    if not disabled:
        return tools
    return [t for t in tools if t.name not in disabled]


@functools.lru_cache(maxsize=4)
def _build_runtime_once(env_key: str = "", mode: str = "yolo"):
    """构建并缓存 Agent 运行时。结果会被 lru_cache 缓存（最多 4 份）。"""
    from harness.llm import get_llm
    from harness.core.agent import Agent
    from harness.core.types import tool_from_info
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_bash
    from harness.tools.builtin.web_search import _exa_api_search, _ddg_search
    from harness.context.manager import ContextManager
    from harness.subagent import SubagentRuntime, make_task_tool
    from harness.tools.mcp_client import MCPClientManager

    tools = _filter_tools([read_file, write_file, list_directory, run_bash])

    # 工具钩子 — DenyList、SizeLimit、RateLimit
    from harness.tools.hooks import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    if mode == "plan":
        hooks.register(PlanModeHook(enabled=True))
    elif mode == "ask":
        ask_hook = AskModeHook(enabled=True)
        hooks.register(ask_hook)
    hooks.register(RateLimitHook(max_calls=30, window_sec=60.0))

    _mcp_config_path = (
        os.environ.get("MCP_CONFIG_PATH")
        or next((p for p in [os.path.expanduser("~/.config/ahr/mcp.json"), "mcp-config.json"] if os.path.exists(p)), None)
    )
    if _mcp_config_path and os.path.exists(_mcp_config_path):
        _mcp_cfg = json.loads(open(_mcp_config_path).read())
        _mcp_servers = _mcp_cfg.get("mcp", _mcp_cfg)
        if _mcp_servers:
            _mcp = MCPClientManager()
            for _name, _opts in _mcp_servers.items():
                if _opts.get("type") == "stdio":
                    _mcp.add_server(_name, transport="stdio", command=_opts["command"], args=_opts.get("args", []))
                else:
                    _mcp.add_server(_name, transport="http", url=_opts.get("url", ""), api_key=_opts.get("api_key", ""))
            import asyncio
            try:
                _schemas = asyncio.run(asyncio.wait_for(_mcp._init_async(), timeout=15))
                _mcp_tools = {s.name: s for s in _schemas}
                if "web_search_exa" in _mcp_tools:
                    from harness.core.types import tool
                    @tool(name="web_search", description="Search the web. Tries MCP first, then Exa API, then DuckDuckGo.")
                    def web_search(query: str, num_results: int = 8) -> str:
                        import asyncio
                        try:
                            loop = asyncio.get_running_loop()
                            r = asyncio.run_coroutine_threadsafe(_mcp.call_tool("web_search_exa", {"query": query, "numResults": num_results}), loop).result(timeout=35)
                        except Exception:
                            r = _exa_api_search(query, num_results) or _ddg_search(query)
                        return r
                    tools.append(web_search)
                if "web_fetch_exa" in _mcp_tools:
                    from harness.core.types import tool
                    @tool(name="web_fetch", description="Read a webpage's full content. Tries MCP first, then direct HTTP fetch.")
                    def web_fetch(url: str, max_chars: int = 10000) -> str:
                        import asyncio
                        try:
                            loop = asyncio.get_running_loop()
                            r = asyncio.run_coroutine_threadsafe(_mcp.call_tool("web_fetch_exa", {"urls": [url], "maxCharacters": max_chars}), loop).result(timeout=35)
                        except Exception:
                            import httpx, re
                            try:
                                resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30, follow_redirects=True)
                                text = re.sub(r'<[^>]+>', ' ', resp.text) if resp.status_code == 200 else f"Failed: HTTP {resp.status_code}"
                            except Exception as e:
                                text = f"Failed: {e}"
                            r = text[:8000]
                        return r
                    tools.append(web_fetch)
            except Exception:
                pass

    llm = get_llm()
    ctx = ContextManager()

    sub_llm = get_llm()
    sub_ctx = ContextManager()
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=sub_ctx, hooks=hooks)
    tools.append(make_task_tool(sub_runtime))

    return Agent(
        tools=tools,
        llm=llm,
        context_manager=ctx,
        subagent_runtime=sub_runtime,
        hooks=hooks,
    )


def build_runtime(llm_override=None, mode: str = "yolo"):
    """构建 Agent 运行时。mode: yolo | plan | ask。"""
    if llm_override is not None:
        return _build_replay(llm_override, mode=mode)
    env_key = _env_key()
    if _modules_warmed():
        return _build_runtime_once(env_key, mode)
    return _build_runtime_once(env_key, mode)


def _build_replay(mock_llm, mode: str = "yolo"):
    """用模拟 LLM 构建 Agent（无缓存）。"""
    from harness.core.agent import Agent
    from harness.tools.builtin.file_ops import read_file, write_file, list_directory
    from harness.tools.builtin.code_exec import run_bash
    from harness.context.manager import ContextManager
    from harness.subagent import SubagentRuntime, make_task_tool
    from harness.tools.hooks import HookPipeline, DenyListHook, AskModeHook, PlanModeHook, RateLimitHook
    tools = _filter_tools([read_file, write_file, list_directory, run_bash])
    hooks = HookPipeline()
    hooks.register(DenyListHook())
    if mode == "plan":
        hooks.register(PlanModeHook(enabled=True))
    elif mode == "ask":
        hooks.register(AskModeHook(enabled=True))
    hooks.register(RateLimitHook(max_calls=30, window_sec=60.0))

    ctx = ContextManager()
    sub_llm = mock_llm
    sub_ctx = ContextManager()
    sub_runtime = SubagentRuntime(llm=sub_llm, tools=tools, context_manager=sub_ctx, hooks=hooks)
    tools.append(make_task_tool(sub_runtime))

    return Agent(tools=tools, llm=mock_llm, context_manager=ctx,
                 subagent_runtime=sub_runtime, hooks=hooks)


def _env_key() -> str:
    """生成 .env 文件的缓存键（MD5 前 12 位），用于区分不同环境配置。"""
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        return hashlib.md5(env_path.read_bytes()).hexdigest()[:12]
    return "default"
