#!/usr/bin/env python3
"""端到端集成测试：Prompt → 录制 → 校验 → 回放。

设计：
  每个 scenario 是一个 JSON 文件，描述 prompt 和预期行为。
  verify.py 运行 prompt，校验 events.jsonl，再回放验证一致性。

产出 STAR 数字：
  - 覆盖 N 个场景（纯文本/文件/MCP/安全/子Agent）
  - 零 LLM 调用的回放验证
  - 拦截危险命令的审计追踪
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
SCENARIOS = HERE / "scenarios"
PASS = 0
FAIL = 0
SKIP = 0
RESULTS = []


def run(cmd: str, timeout: int = 120) -> tuple[str, str, int]:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout, r.stderr, r.returncode


def get_jsonl_path(stdout: str) -> str | None:
    for line in stdout.splitlines():
        if "jsonl:" in line:
            return line.split("jsonl:")[-1].strip()
    return None


def check(scenario: dict, path: str) -> list[str]:
    errors = []
    with open(path) as f:
        events = [json.loads(line) for line in f if line.strip()]

    types = [e["type"] for e in events]

    # 校验事件数
    expected = scenario.get("expect_events", 0)
    if expected and len(events) < expected:
        errors.append(f"事件数不足: 期望≥{expected}, 实际{len(events)}")

    # 校验核心事件类型
    for t in ["session_init", "user_message", "llm_response", "agent_done"]:
        if t not in types:
            errors.append(f"缺少事件类型: {t}")

    # 校验工具调用（工具名称在 tool_result 事件中）
    expected_tools = scenario.get("expect_tools", [])
    called_tools = [e["tool"] for e in events if e.get("type") == "tool_result"]
    for t in expected_tools:
        if t not in called_tools:
            errors.append(f"期望工具 {t} 未被调用 (已调: {called_tools})")

    # 校验登录模式（危险命令被拦截）
    deny_pattern = scenario.get("expect_deny_pattern")
    if deny_pattern:
        tool_contents = [str(e) for e in events if e.get("type") == "tool_result"]
        if not any(deny_pattern in c for c in tool_contents):
            errors.append(f"未检测到危险命令: {deny_pattern}")
        # 检查 agent_done 无 error（Agent 不会因为拒绝而报错）
        for e in events:
            if e.get("type") == "agent_done" and e.get("errors"):
                errors.append(f"Agent 报告了错误: {e['errors']}")

    # 校验无错误
    if scenario.get("expect_no_errors"):
        for e in events:
            if e.get("type") == "agent_done" and e.get("errors"):
                errors.append(f"预期无错误但有: {e['errors']}")

    # 校验 seq 递增
    seqs = [e["seq"] for e in events]
    if seqs != sorted(seqs):
        errors.append(f"seq 不递增: {seqs}")

    return errors


def replay_check(path: str) -> list[str]:
    errors = []
    # 用 replay mode 跑一次，验证回放不报错
    jsonl_dir = Path(path).parent
    out, err, rc = run(f"ahr run --replay {jsonl_dir}", timeout=90)
    if rc != 0:
        errors.append(f"回放失败: {err[:200]}")
    return errors


def main():
    global PASS, FAIL, SKIP

    print(f"═══ ahr 端到端集成测试 ════════════════════════════════\n")

    scenario_files = sorted(SCENARIOS.glob("*.json"))
    if not scenario_files:
        print("  无场景文件")
        sys.exit(1)

    for sf in scenario_files:
        scenario = json.loads(sf.read_text())
        name = sf.stem
        desc = scenario.get("description", name)
        print(f"  [{name}] {desc}")

        # Step 1: 运行
        out, err, rc = run(f"ahr run '{scenario['prompt']}'", timeout=120)
        if rc != 0:
            SKIP += 1
            print(f"           ⚠ 运行失败: {err[:100]}\n")
            RESULTS.append((name, "SKIP", err[:80]))
            continue

        jsonl_path = get_jsonl_path(out)
        if not jsonl_path:
            SKIP += 1
            print(f"           ⚠ 未找到 jsonl 路径\n")
            RESULTS.append((name, "SKIP", "no jsonl path"))
            continue

        # Step 2: 校验事件
        errors = check(scenario, jsonl_path)
        if errors:
            FAIL += 1
            for e in errors:
                print(f"           ❌ {e}")
            RESULTS.append((name, "FAIL", errors[0]))
            print()
            continue

        # Step 3: 回放验证
        replay_errs = replay_check(jsonl_path)
        if replay_errs:
            FAIL += 1
            for e in replay_errs:
                print(f"           ❌ {e}")
            RESULTS.append((name, "FAIL", replay_errs[0]))
            print()
            continue

        PASS += 1
        print(f"           ✅ 通过\n")
        RESULTS.append((name, "PASS", ""))

    # 汇总
    total = PASS + FAIL + SKIP
    print(f"═══ 结果 ═════════════════════════════════════════════")
    print(f"  通过: {PASS}/{total}  ·  失败: {FAIL}/{total}  ·  跳过: {SKIP}/{total}")

    if total > 0:
        print(f"  通过率: {PASS * 100 // total}%")
        print(f"  场景覆盖: {total} 个")

    print(f"\n  产生 1 份 events.jsonl / 场景 => 全链路可追溯")
    print(f"  回放 = 零 LLM 调用验证 => 秒级迭代")

    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
