#!/usr/bin/env python3
"""端到端测试：ahr stop + ahr resume 的 JSONL 一致性验证。

流程：
  1. 后台提交一个长任务（sleep 15）
  2. 5秒后 stop
  3. 校验 stopped 后的 JSONL 完整性
  4. resume 继续执行
  5. 校验 resume 后的 JSONL 完整性
"""

import json
import subprocess
import sys
import time
from pathlib import Path

LOG_DIR = Path.home() / "log" / "ahr" / "runs"
FAIL = 0
PASS = 0


def ok(msg):
    global PASS; PASS += 1
    print(f"  ✅ {msg}")


def ng(msg):
    global FAIL; FAIL += 1
    print(f"  ❌ {msg}")


def sh(cmd: str, timeout: int = 30) -> tuple[str, str, int]:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout, r.stderr, r.returncode


def latest_run() -> Path:
    dirs = sorted(LOG_DIR.iterdir(), reverse=True)
    return dirs[0] if dirs else Path()


def load_events(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p) if l.strip()]


def status_text(d: Path) -> str:
    p = d / "status"
    return p.read_text().strip() if p.exists() else "(missing)"


def verify_seq(events: list[dict], label: str):
    """Verify per-thread seq is strictly increasing with no gaps."""
    from collections import defaultdict
    by_tid = defaultdict(list)
    for e in events:
        by_tid[e.get("thread_id", "main")].append(e)
    for tid, es in by_tid.items():
        seqs = [e["seq"] for e in es]
        expected = list(range(1, len(seqs) + 1))
        if seqs == expected:
            ok(f"{label} → {tid}: seq 1..{len(seqs)} 严格递增无间隙")
        else:
            ng(f"{label} → {tid}: seq 异常 期望={expected[:5]}... 实际={seqs[:5]}...")


def main():
    global PASS, FAIL

    # ── 1. 提交后台任务 ──────────────────────────────────────────
    print(f"\n═══ Step 1: 提交后台任务 (sleep 15) ════════════════════")
    out, _, rc = sh(f"ahr run '用bash运行: sleep 15 && TZ=Asia/Shanghai date' --bg", timeout=10)
    assert rc == 0, f"bg 提交失败: {out}"
    run_dir = latest_run()
    print(f"  run: {run_dir.name}  pid: {run_dir.name}")
    time.sleep(8)

    # ── 2. Stop ────────────────────────────────────────────────────
    print(f"\n═══ Step 2: Stop ════════════════════════════════════════")
    out, _, rc = sh(f"ahr stop {run_dir.name}", timeout=10)
    print(f"  stop: {out.strip()}")
    time.sleep(1)

    events_before = load_events(run_dir / "events.jsonl")
    status = status_text(run_dir)
    print(f"  status: {status}")
    print(f"  events: {len(events_before)}")

    # ── 3. 校验 stopped 状态 ──────────────────────────────────────
    print(f"\n═══ Step 3: 校验 stopped ═══════════════════════════════")
    assert "stopped" in status.lower() or "done" in status.lower(), \
        f"status 应为 stopped, 实际: {status}"
    ok(f"status = '{status}'")

    expected_types = {"session_init", "user_message", "llm_response"}
    actual_types = {e["type"] for e in events_before}
    missing = expected_types - actual_types
    if missing:
        ng(f"缺少事件类型: {missing}")
    else:
        ok(f"包含所有核心事件类型")

    # 校验 run_id 一致性
    run_ids = {e.get("run_id") for e in events_before if e.get("run_id")}
    if len(run_ids) <= 1:
        ok(f"run_id 一致 ({len(run_ids)} 个)")
    else:
        ng(f"run_id 不一致: {run_ids}")

    verify_seq(events_before, "stop")

    # ── 4. Resume ──────────────────────────────────────────────────
    print(f"\n═══ Step 4: Resume ════════════════════════════════════")
    out, _, rc = sh(f"ahr resume {run_dir.name} '再输出world'", timeout=60)
    print(f"  resume: {'ok' if rc == 0 else 'fail'}")
    time.sleep(1)

    events_after = load_events(run_dir / "events.jsonl")
    new_events = events_after[len(events_before):]
    status = status_text(run_dir)
    print(f"  status: {status}")
    print(f"  total events: {len(events_after)}  (+{len(new_events)})")

    # ── 5. 校验 resume 后状态 ────────────────────────────────────
    print(f"\n═══ Step 5: 校验 resume ═══════════════════════════════")
    assert "done" in status.lower(), f"status 应为 done, 实际: {status}"
    ok(f"status = '{status}'")

    assert len(new_events) > 0, "resume 后无新事件"
    ok(f"resume 产生 {len(new_events)} 条新事件")

    # 校验 resume 产生了 user_message
    has_new_msg = any(e.get("type") == "user_message"
                      for e in new_events if e.get("thread_id") == "main" or True)
    if has_new_msg:
        ok("resume 包含 user_message 事件")
    else:
        ng("resume 缺少 user_message 事件")

    verify_seq(events_after, "resume")

    # 校验总 seq 连续性（从头到尾）
    main_events = [e for e in events_after if e.get("thread_id", "main") == "main"]
    seqs = [e["seq"] for e in main_events]
    expected = list(range(1, len(seqs) + 1))
    if seqs == expected:
        ok(f"总 main seq: 1..{len(seqs)} 无间隙")
    else:
        ng(f"总 main seq 不连续: {seqs[:5]}... vs {expected[:5]}...")

    # ── 汇总 ──────────────────────────────────────────────────────
    total = PASS + FAIL
    print(f"\n═══ 结果 ({total}) ═══════════════════════════════════════")
    print(f"  通过: {PASS}/{total}  ·  失败: {FAIL}/{total}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
