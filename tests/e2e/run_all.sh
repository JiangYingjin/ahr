#!/bin/bash
# 一键运行所有端到端集成测试
# 用法: bash tests/e2e/run_all.sh [--no-smoke] [-v]

set -e
cd "$(dirname "$0")/../.."

echo "══════════════════════════════════════════════════"
echo "  ahr 端到端集成测试 (pytest)"
echo "══════════════════════════════════════════════════"
echo "  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  工作目录: $(pwd)"
echo ""

NO_SMOKE=""
VERBOSE=""
for arg in "$@"; do
    [ "$arg" = "--no-smoke" ] && NO_SMOKE="--no-smoke"
    [ "$arg" = "-v" ] && VERBOSE="-v"
done

.venv/bin/python -m pytest tests/e2e/ $NO_SMOKE $VERBOSE --tb=short -q 2>&1
EXIT_CODE=$?

echo ""
echo "══════════════════════════════════════════════════"
echo "  报告: tests/e2e/report.txt"
echo "══════════════════════════════════════════════════"
echo ""
echo "  跳过 live smoke: use --no-smoke (or set AHR_SKIP_LIVE=1)"
echo "  包含 live smoke: run without --no-smoke"
echo ""

# Capture output for report
.venv/bin/python -m pytest tests/e2e/ --tb=short -q > tests/e2e/report.txt 2>&1 || true

exit $EXIT_CODE
