#!/usr/bin/env python3
"""验证工具注册与 MCP Web 工具连通性。

注意：在同步上下文中调用 build_runtime()，避免 asyncio.run 冲突。

用法：
  python3 examples/05_verify_mcp_tools.py
"""

import sys
from ahr.factory import build_runtime

FAIL = 0
PASS = 0


def ok(msg: str):
    global PASS; PASS += 1
    print(f"  ✅ {msg}")


def ng(msg: str):
    global FAIL; FAIL += 1
    print(f"  ❌ {msg}")


def main():
    # 在同步上下文中构建 runtime（避免 asyncio.run 冲突）
    runtime = build_runtime()

    # 1. 列出所有已注册工具
    tools = runtime.tool_executor._tools
    print(f"\n── 已注册工具（{len(tools)} 个）────────────")
    for name in sorted(tools):
        print(f"  • {name}")

    # 2. 验证核心工具
    core = ["read_file", "write_file", "list_directory", "run_python", "run_bash"]
    for t in core:
        if t in tools:
            ok(f"{t} 已注册")
        else:
            ng(f"{t} 未注册（核心工具缺失）")

    # 3. 验证 Web 工具（MCP 或 HTTP fallback）
    print(f"\n── Web 工具 ───────────────────────────────")
    if "web_search" in tools:
        ok("web_search 已注册")
        try:
            result = tools["web_search"].invoke({"query": "Python agent framework", "num_results": 2})
            ok(f"web_search 返回 {len(str(result))} 字符")
        except Exception as e:
            ng(f"web_search 执行失败: {e}")
    else:
        ok("web_search 未注册（无 MCP 配置时跳过）")

    if "web_fetch" in tools:
        ok("web_fetch 已注册")
    else:
        ok("web_fetch 未注册（无 MCP 配置时跳过）")

    # 4. 验证子 agent 工具
    if "task" in tools:
        ok("task（子 agent 委派）已注册")
    else:
        ng("task 未注册")

    print(f"\n── 结果 ──────────────────────────────────")
    total = PASS + FAIL
    print(f"  通过: {PASS}/{total}  ·  失败: {FAIL}/{total}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
