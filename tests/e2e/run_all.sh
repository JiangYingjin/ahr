#!/bin/bash
# 一键运行所有端到端集成测试
# 用法: bash tests/e2e/run_all.sh

set -e
cd "$(dirname "$0")/../.."

echo "══════════════════════════════════════════════════"
echo "  ahr 端到端集成测试"
echo "══════════════════════════════════════════════════"
echo "  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  工作目录: $(pwd)"
echo ""

UV_PYTHON="$HOME/.local/share/uv/tools/ahr/bin/python3"

if [ ! -f "$UV_PYTHON" ]; then
    echo "❌ 未找到 ahr uv tool，请先运行: uv tool install --editable ."
    exit 1
fi

"$UV_PYTHON" tests/e2e/verify.py
EXIT_CODE=$?

echo ""
echo "══════════════════════════════════════════════════"
echo "  报告: tests/e2e/report.txt"
echo "══════════════════════════════════════════════════"

exit $EXIT_CODE
