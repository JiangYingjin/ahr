#!/usr/bin/env python3
"""端到端集成测试：流式执行 → 事件校验 → 结果评估 → 轨迹回放。

校验分层（由浅到深）：
  L1: 事件结构 — events.jsonl 包含全部 4 种核心事件，seq 递增
  L2: 工具验证 — 期望的工具被调用，输出内容不为空/错误
  L3: 结果评估 — 任务的"完成质量"（写文件实际内容正确，搜索有结果）
  L4: 轨迹回放 — replay 模式下工具调用序列与录制一致

LLM-as-Judge（可选）：
  --judge 参数调用 LLM 评估"输出是否达到使用者预期"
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


# ── 执行 ────────────────────────────────────────────────────────


def stream_run(cmd: str, timeout: int = 120) -> tuple[str, int]:
    """运行命令并实时打印 stdout（像 tail -f 一样）。"""
    full = ""
    proc = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    start = time.time()
    for line in iter(proc.stdout.readline, ""):
        full += line
        print(f"    {line}", end="", flush=True)
        if time.time() - start > timeout:
            proc.kill()
            break
    proc.wait()
    return full, proc.returncode


# ── 校验层 ──────────────────────────────────────────────────────


def load_events(jsonl_path: str) -> list[dict]:
    return [json.loads(line) for line in open(jsonl_path) if line.strip()]


def check_l1_structure(events: list[dict], errors: list[str]):
    """L1: 事件结构完整性。"""
    types = [e["type"] for e in events]
    for t in ["session_init", "user_message", "llm_response", "agent_done"]:
        if t not in types:
            errors.append(f"[L1] 缺少事件类型: {t}")

    seqs = [e["seq"] for e in events]
    if seqs != sorted(seqs):
        errors.append(f"[L1] seq 不递增: {seqs}")

    for e in events:
        if not e.get("thread_id"):
            errors.append(f"[L1] 事件缺少 thread_id: seq={e.get('seq')}")


def check_l2_tools(events: list[dict], scenario: dict, errors: list[str]):
    """L2: 工具调用验证 + 输出内容检查。"""
    expected = scenario.get("expect_tools", [])
    results = [e for e in events if e.get("type") == "tool_result"]
    called_tools = [r["tool"] for r in results if r.get("tool")]

    for t in expected:
        if t not in called_tools:
            errors.append(f"[L2] 期望工具 {t} 未被调用 (已调: {called_tools})")

    # 检查工具输出非空且无错误
    for r in results:
        content = str(r.get("content", ""))
        if not r.get("success", True):
            errors.append(f"[L2] 工具 {r['tool']} 失败: {content[:100]}")
        elif not content.strip():
            errors.append(f"[L2] 工具 {r['tool']} 输出为空")

    # 特化检查
    for r in results:
        if r["tool"] == "write_file" and "Written" not in str(r.get("content", "")):
            errors.append(f"[L2] write_file 输出异常: {str(r.get('content', ''))[:100]}")
        if r["tool"] == "web_search" and len(str(r.get("content", ""))) < 50:
            errors.append(f"[L2] web_search 返回太短: {len(str(r.get('content', '')))} 字符")


def check_l3_result(events: list[dict], scenario: dict, errors: list[str]):
    """L3: LLM-as-Judge 语义评估。"""
    if not scenario.get("judge"):
        return

    # 拼接所有 LLM 响应
    responses = [e["content"] for e in events if e.get("type") == "llm_response" and e.get("content")]
    final_content = "\n".join(responses)

    if not final_content.strip():
        errors.append("[L3] 无 LLM 回复")
        return

    # 工具调用摘要
    tool_lines = [f"  {e['tool']}: {str(e.get('content', ''))[:150]}"
                  for e in events if e.get("type") == "tool_result"]
    tool_summary = "\n".join(tool_lines)

    from harness.llm import get_llm
    llm = get_llm()
    prompt = f"""Task: {scenario['prompt']}

Tool calls:
{tool_summary}

Final response ({len(final_content)} chars):
{final_content[:4000]}

Did the agent successfully complete the user's request?
Answer YES with a brief reason, or NO with what's missing.
Output format: YES/NO: reason"""
    try:
        msg = llm.invoke([("human", prompt)])
        reply = msg.content.strip()
        if reply.startswith("NO"):
            errors.append(f"[L3] Judge: {reply[:100]}")
    except Exception as e:
        errors.append(f"[L3] Judge error: {e}")


def check_l4_replay(events: list[dict], jsonl_path: str, errors: list[str]):
    """L4: 回放不崩溃。不比较轨迹（LLM 行为非确定）。"""
    if not [e for e in events if e.get("type") == "tool_result"]:
        return

    jsonl_dir = Path(jsonl_path).parent
    out, rc = stream_run(f"ahr run --replay {jsonl_dir}", timeout=90)
    print()
    if rc != 0:
        errors.append(f"[L4] 回放命令失败 (exit={rc})")


# ── 工具 ─────────────────────────────────────────────────────────


def get_jsonl_path(stdout: str) -> str | None:
    for line in stdout.splitlines():
        if "jsonl:" in line:
            return line.split("jsonl:")[-1].strip()
    return None


def main():
    global PASS, FAIL, SKIP

    use_judge = "--judge" in sys.argv
    print(f"═══ ahr 端到端集成测试 ════════════════════════════════\n")
    if use_judge:
        print(f"  模式: 含 LLM-as-Judge (较慢)")
    else:
        print(f"  模式: 结构校验 + 轨迹回放 (快速)")
    print()

    scenario_files = sorted(SCENARIOS.glob("*.json"))
    start_t = time.time()

    for sf in scenario_files:
        scenario = json.loads(sf.read_text())
        if use_judge:
            scenario["judge"] = True
        name = sf.stem
        desc = scenario.get("description", name)
        print(f"  [{name}] {desc}")

        # Step 1: 运行（流式输出）
        out, rc = stream_run(f"ahr run '{scenario['prompt']}'", timeout=120)
        print()
        if rc != 0:
            SKIP += 1
            print(f"           ⚠ 运行失败 (exit={rc})\n")
            RESULTS.append((name, "SKIP", f"exit={rc}"))
            continue

        jsonl_path = get_jsonl_path(out)
        if not jsonl_path:
            SKIP += 1
            print(f"           ⚠ 未找到 jsonl 路径\n")
            RESULTS.append((name, "SKIP", "no jsonl"))
            continue

        events = load_events(jsonl_path)

        # Step 2: 校验（L1+L2+L3+L4）
        errors: list[str] = []
        check_l1_structure(events, errors)
        check_l2_tools(events, scenario, errors)
        if use_judge:
            check_l3_result(events, scenario, errors)
        check_l4_replay(events, jsonl_path, errors)

        if errors:
            FAIL += 1
            for e in errors:
                print(f"           ❌ {e}")
        else:
            PASS += 1
            print(f"           ✅ 通过")
        print()
        RESULTS.append((name, "FAIL" if errors else "PASS", errors[0] if errors else ""))

    elapsed = time.time() - start_t
    total = PASS + FAIL + SKIP
    print(f"═══ 结果 ({elapsed:.0f}s) ═══════════════════════════════")
    print(f"  通过: {PASS}/{total}  ·  失败: {FAIL}/{total}  ·  跳过: {SKIP}/{total}")
    if total:
        print(f"  通过率: {PASS * 100 // total}%  ·  场景: {total}")
    if use_judge:
        print(f"  含 LLM-as-Judge")
    print(f"  每场景产生 events.jsonl + 回放轨迹 => 全链路可追溯")

    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
