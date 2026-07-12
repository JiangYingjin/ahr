#!/bin/bash
# e2e: stop + resume — bash 版
# 验证 JSONL seq 连续性和事件完整性

set -e
cd ~/proj/ahr
PASS=0; FAIL=0
LOGDIR=~/log/ahr/runs

ok() { PASS=$((PASS+1)); echo "  ✅ $1"; }
ng() { FAIL=$((FAIL+1)); echo "  ❌ $1"; }

echo "═══ Step 1: 提交后台任务 ═══════════════════════"
ahr run "用bash运行：sleep 15 && TZ=Asia/Shanghai date" --bg 2>&1 | head -1
sleep 8
RUN=$(ls -t "$LOGDIR" | head -1)
echo "  run: $RUN"

echo -e "\n═══ Step 2: Stop ═════════════════════════════════"
ahr stop "$RUN" 2>&1
sleep 1
S=$(cat "$LOGDIR/$RUN/status" 2>/dev/null || echo "?")
N=$(wc -l < "$LOGDIR/$RUN/events.jsonl" 2>/dev/null || echo 0)
echo "  status: $S  events: $N"

# 校验 4 种核心事件
for t in session_init user_message llm_response; do
    grep -q "\"type\": \"$t\"" "$LOGDIR/$RUN/events.jsonl" && ok "$t 存在" || ng "$t 缺失"
done

# 校验 seq 递增
python3 -c "
import json
events = [json.loads(l) for l in open('$LOGDIR/$RUN/events.jsonl') if l.strip()]
seqs = [e['seq'] for e in events]
assert seqs == sorted(seqs) and len(seqs) == len(set(seqs)), f'seq 异常: {seqs}'
print(f'  ✅ seq 1..{len(seqs)} 严格递增')
" 2>&1

echo -e "\n═══ Step 3: Resume ════════════════════════════════"
ahr resume "$RUN" "再输出world" 2>&1 | tail -3
sleep 1
N2=$(wc -l < "$LOGDIR/$RUN/events.jsonl" 2>/dev/null || echo 0)
S2=$(cat "$LOGDIR/$RUN/status" 2>/dev/null || echo "?")
echo "  status: $S2  events: $((N2 - N)) 新增  total: $N2"

# 校验 resume 后 seq 连续性
python3 -c "
import json
events = [json.loads(l) for l in open('$LOGDIR/$RUN/events.jsonl') if l.strip()]
seqs = [e['seq'] for e in events]
expected = list(range(1, len(seqs) + 1))
assert seqs == expected, f'resume 后 seq 不连续: {seqs}'
print(f'  ✅ main seq 1..{len(seqs)} 无间隙')
" 2>&1

echo -e "\n═══ 结果 ═══════════════════════════════════════════"
echo "  通过: $PASS/$((PASS+FAIL))  ·  失败: $FAIL/$((PASS+FAIL))"
[ "$FAIL" -eq 0 ]
