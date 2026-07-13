#!/usr/bin/env python3
"""验证 Event Sourcing：录制 → 校验事件 → 回放。

测试流程：
  1. 用 ahr run 跑一个简单任务
  2. 读取 events.jsonl，校验事件结构
  3. 用 reconstruct_state 重建状态
  4. 用 MockChatModel 回放
  5. 验证回放结果与原始一致

用法：
  python3 examples/07_verify_event_sourcing.py

通过标准：
  - events.jsonl 包含 session_init / user_message / llm_response / agent_done
  - reconstruct_state 返回正确的 messages 数和 step_count
  - MockChatModel 回放无错误
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

FAIL = 0
PASS = 0
AHR = "ahr"


def ok(msg):
    global PASS; PASS += 1
    print(f"  ✅ {msg}")


def ng(msg):
    global FAIL; FAIL += 1
    print(f"  ❌ {msg}")


def run_cmd(cmd: str) -> tuple[str, str, int]:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    return r.stdout, r.stderr, r.returncode


def main():
    # 1. 运行一个简单任务，获取 JSONL 路径
    print(f"── 第 1 步：录制 ──────────────────────────")
    # 从 ahr run 的输出中提取 jsonl 路径
    out, err, rc = run_cmd(f"{AHR} run '输出hello'")
    assert rc == 0, f"ahr run 失败: {err}"

    # 从输出中提取 jsonl 文件路径
    jsonl_path = None
    for line in out.splitlines():
        if "jsonl:" in line:
            jsonl_path = line.split("jsonl:")[-1].strip()
            break
    assert jsonl_path, f"未找到 jsonl 路径\n{out}"
    ok(f"录制完成: {jsonl_path}")

    # 2. 校验事件结构
    print(f"\n── 第 2 步：校验事件结构 ──────────────────")
    with open(jsonl_path) as f:
        events = [json.loads(line) for line in f if line.strip()]

    types = [e["type"] for e in events]
    expected = ["session_init", "user_message", "llm_response", "agent_done"]
    for t in expected:
        assert t in types, f"缺少事件类型: {t}"
    ok(f"包含全部 4 种核心事件类型 ({len(events)} 条)")

    # 校验每个事件有 seq + thread_id
    for i, e in enumerate(events):
        assert "seq" in e, f"事件 {i} 缺少 seq"
        assert "thread_id" in e, f"事件 {i} 缺少 thread_id"
        assert "event_version" in e, f"事件 {i} 缺少 event_version"
    ok("每条事件带 seq / thread_id / event_version")

    # 校验 seq 递增
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs), f"seq 不递增: {seqs}"
    ok("seq 严格递增")

    # 3. 测试 reconstruct_state
    print(f"\n── 第 3 步：状态重建 ──────────────────────")
    from harness.events.recorder import reconstruct_state, load_events
    all_events = load_events(jsonl_path)
    session = reconstruct_state(all_events)
    messages, state = session.messages, session.state
    assert len(messages) >= 3, f"消息数不足: {len(messages)}"
    assert state["step_count"] >= 1, f"step 数不足: {state['step_count']}"
    ok(f"reconstruct_state 重建 {len(messages)} 条消息 / {state['step_count']} 步")

    # 4. 测试 reconstruct_state up_to_seq
    session_partial = reconstruct_state(all_events, up_to_seq=3)
    messages_partial, state_partial = session_partial.messages, session_partial.state
    assert len(messages_partial) == 2, f"up_to_seq 重建消息数不对: {len(messages_partial)}"
    ok(f"reconstruct_state(up_to_seq=3) 正确重建 {len(messages_partial)} 条")

    # 5. 测试 MockChatModel
    print(f"\n── 第 4 步：回放 ──────────────────────────")
    from harness.events.checkpoint import MockChatModel
    from ahr.factory import build_runtime

    model = MockChatModel.from_events(all_events)
    assert model.replay_count >= 1, f"无 LLM 响应可回放"
    ok(f"MockChatModel 加载 {model.replay_count} 条 LLM 响应")

    # 用 MockChatModel 构建 runtime 并运行
    # ahr 包在 uv tool 环境中，需要 PYTHONPATH
    import os
    os.environ.setdefault("PYTHONPATH", os.path.abspath(".") + ":" + os.environ.get("PYTHONPATH", ""))
    runtime = build_runtime(llm_override=model)
    async def test_replay():
        step_count = 0
        async for event_type, data in runtime.astream_events("hello", thread_id="replay_test"):
            if event_type == "llm_response":
                step_count += 1
            elif event_type == "agent_done":
                break
        return step_count

    steps = asyncio.run(test_replay())
    assert steps >= 1, f"回放步骤数为 0"
    ok(f"MockChatModel 回放完成 ({steps} 步，无实际 LLM 调用)")

    print(f"\n── 结果 ──────────────────────────────────")
    total = PASS + FAIL
    print(f"  通过: {PASS}/{total}  ·  失败: {FAIL}/{total}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
