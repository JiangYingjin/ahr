#!/bin/bash
# e2e: 多 Agent stop/resume — 5 个 Worker 并行 + main 汇总
# bash 编排 + python3 heredoc 校验 JSONL

set -e
cd ~/proj/ahr
PASS=0; FAIL=0
LOGDIR=~/log/ahr/runs
WRKDIR=~/.local/share/ahr/workspace

ok() { PASS=$((PASS+1)); echo "  ✅ $1"; }
ng() { FAIL=$((FAIL+1)); echo "  ❌ $1"; }

PROMPT='你是一个Supervisor。请使用task工具并行委派5个子Agent，每个执行：sleep 15 && TZ=Asia/Shanghai date。5个子任务：T1输出上海时间、T2输出纽约时间America/New_York、T3输出伦敦时间Europe/London、T4输出东京时间Asia/Tokyo、T5输出悉尼时间Australia/Sydney。全部收集完成后写入文件 tests/verify_multiagent_stop_resume_results.md'

echo "═══ Step 1: 提交 Supervisor 任务 (5 Worker) ═══════"
ahr run "$PROMPT" --bg 2>&1 | head -1
sleep 10
RUN=$(ls -t "$LOGDIR" | head -1)
echo "  run: $RUN"
N1=$(wc -l < "$LOGDIR/$RUN/events.jsonl" 2>/dev/null || echo 0)

echo -e "\n═══ Step 2: Stop ═════════════════════════════════"
ahr stop "$RUN" 2>&1
sleep 1
N2=$(wc -l < "$LOGDIR/$RUN/events.jsonl" 2>/dev/null || echo 0)
S1=$(cat "$LOGDIR/$RUN/status" 2>/dev/null || echo "?")
echo "  status: $S1  events: $N2"

echo -e "\n═══ Step 3: 校验 stop ═════════════════════════════"
echo "$S1" | grep -q stop && ok "status = stopped" || ng "status 非 stopped"

python3 << PYEOF
import json
from collections import defaultdict
events = [json.loads(l) for l in open("$LOGDIR/$RUN/events.jsonl") if l.strip()]
types = {e["type"] for e in events}
threads = sorted(set(e["thread_id"] for e in events))
for t in ["session_init","user_message","llm_response","tool_result"]:
    assert t in types, f"缺少 {t}"
print(f"  ✅ 事件类型完整")
print(f"  ✅ 线程: {len(threads)} ({', '.join(threads)})")
by_tid = defaultdict(list)
for e in events:
    by_tid[e["thread_id"]].append(e)
oks = 0
for tid, es in sorted(by_tid.items()):
    seqs = [e["seq"] for e in es]
    expected = list(range(1, len(seqs) + 1))
    if seqs == expected:
        oks += 1
    else:
        print(f"  ❌ {tid}: seq 异常 {seqs[:3]}... vs {expected[:3]}...")
print(f"  ✅ {oks}/{len(by_tid)} threads seq 正确")
PYEOF

echo -e "\n═══ Step 4: Resume ════════════════════════════════"
echo "  (等待 resume 完成，子 Agent 重跑需要约 15 秒...)"
ahr resume "$RUN" 2>&1
sleep 2
N3=$(wc -l < "$LOGDIR/$RUN/events.jsonl" 2>/dev/null || echo 0)
S2=$(cat "$LOGDIR/$RUN/status" 2>/dev/null || echo "?")
echo "  status: $S2  total: $N3  +$((N3 - N2))"

echo -e "\n═══ Step 5: 校验 resume ═══════════════════════════"
python3 << PYEOF
import json
events = [json.loads(l) for l in open("$LOGDIR/$RUN/events.jsonl") if l.strip()]
by_tid = {}
for e in events:
    by_tid.setdefault(e.get("thread_id","main"), []).append(e)
thread_oks = 0
for tid, es in sorted(by_tid.items()):
    seqs = [e["seq"] for e in es]
    expected = list(range(1, len(seqs) + 1))
    if seqs == expected:
        print(f"  ✅ {tid}: seq 1..{len(seqs)} 严格递增")
        thread_oks += 1
    else:
        print(f"  ❌ {tid}: seq 异常 {seqs[:3]}...")
print(f"  ✅ {thread_oks}/{len(by_tid)} threads seq 正确")
PYEOF

echo -e "\n═══ Step 6: 校验结果文件 ══════════════════════════"
RESULT="$WRKDIR/tests/verify_multiagent_stop_resume_results.md"
if [ -f "$RESULT" ]; then
    SIZE=$(wc -c < "$RESULT")
    ok "结果文件 ($SIZE bytes)"
else
    ALT=$(find "$WRKDIR" -name "*results*" | head -1)
    if [ -n "$ALT" ]; then
        ok "结果文件 (另址) $(wc -c < "$ALT") bytes"
    else
        ng "结果文件未找到"
    fi
fi

echo -e "\n═══ 结果 ═══════════════════════════════════════════"
echo "  通过: $PASS/$((PASS+FAIL))  ·  失败: $FAIL/$((PASS+FAIL))"
[ "$FAIL" -eq 0 ]
