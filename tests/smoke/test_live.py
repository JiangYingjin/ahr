"""Live smoke test — 单提示词正交覆盖多能力。

覆盖：task 多 Agent 编排、并行执行、工具链穿透、结果聚合、
计时、大输出截断（tool-output store）、read_file 回读截断文件。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.framework.assertions import (
    assert_event_types, assert_seq_monotonic, assert_no_orphan_tool_results,
    assert_no_errors, assert_meta_matches_events, assert_meta_present,
)


SMOKE_PROMPT = (
    'Delegate TWO sub-tasks in parallel using the task tool: '
    '(1) run "echo NY: $(TZ=US/Eastern date)" via bash, '
    '(2) run "echo TOKYO: $(TZ=Asia/Tokyo date)" via bash. '
    'Then print a summary with both times. '
    'After that, run bash "seq 1 5000" to generate 5000 lines, '
    'find the truncated file path in the output and read it back '
    'using read_file, then confirm you can see line 1 and line 5000.'
)


def run_ahr(prompt: str, timeout: int = 120) -> tuple[str, int, str | None, Path | None]:
    proc = subprocess.Popen(
        ["ahr", "run", prompt],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    out_lines = list(proc.stdout)
    proc.wait()
    out = "".join(out_lines)

    jsonl_path = meta_path = None
    for line in out_lines:
        if "jsonl:" in line:
            p = line.split("jsonl:")[-1].strip()
            jsonl_path = p
            meta_path = str(Path(p).parent / "meta.json")
    return out, proc.returncode, jsonl_path, meta_path


def _dump_debug(out: str, events: list[dict] | None, meta: dict | None):
    """打印详尽调试信息。"""
    lines = ["=" * 60, "  DEBUG: ahr smoke test failure", "=" * 60]
    lines.append("--- STDOUT/STDERR ---")
    lines.append(out[:2000])
    if events is not None:
        lines.append(f"--- EVENTS ({len(events)} total) ---")
        by_type: dict[str, int] = {}
        for e in events:
            by_type[e["type"]] = by_type.get(e["type"], 0) + 1
        for t, n in sorted(by_type.items()):
            lines.append(f"  {t}: {n}")
        llm_resp = [e for e in events if e["type"] == "llm_response"]
        for i, e in enumerate(llm_resp):
            tc = e.get("tool_calls", [])
            dur = e.get("duration_ms", "?")
            ttft = e.get("ttft_ms", "?")
            tps = e.get("tps", "?")
            lines.append(f"  llm_response[{i}]: tools={len(tc)} duration={dur}ms ttft={ttft}ms tps={tps}")
        tool_rs = [e for e in events if e["type"] == "tool_result"]
        for i, e in enumerate(tool_rs):
            lines.append(f"  tool_result[{i}]: {e.get('tool')} success={e.get('success')}")
    if meta is not None:
        lines.append(f"--- META.JSON ---")
        for k, v in sorted(meta.items()):
            lines.append(f"  {k}: {v}")
    print("\n".join(lines), file=sys.stderr)


class TestLiveSmoke:
    """单提示词多维度端到端冒烟测试。"""

    @pytest.mark.smoke
    def test_smoke(self):
        out, rc, jsonl_path, meta_path = run_ahr(SMOKE_PROMPT)
        events: list[dict] | None = None
        meta: dict | None = None

        try:
            assert rc == 0, f"ahr run exit code {rc}"

            assert jsonl_path, "JSONL 路径未在输出中找到"
            jp = Path(jsonl_path)
            assert jp.exists(), f"events.jsonl 不存在: {jp}"

            assert meta_path, "meta.json 路径未找到"
            mp = Path(meta_path)
            assert mp.exists(), f"meta.json 不存在: {mp}"

            events = [json.loads(l) for l in jp.open() if l.strip()]
            assert len(events) >= 4, f"事件数={len(events)}，过少"

            # 1. 事件类型覆盖
            assert_event_types(events, {"session_init", "user_message", "llm_response", "tool_result", "agent_done"})
            # 2. seq 单调递增
            assert_seq_monotonic(events)
            # 3. 无孤立 tool_result
            assert_no_orphan_tool_results(events)
            # 4. 多 Agent 并行：至少 2 个 task 工具调用（验证并行委派）
            task_calls = sum(1 for e in events if e["type"] == "tool_result" and e.get("tool") == "task")
            assert task_calls >= 2, f"task 调用仅 {task_calls} 次（预期 ≥2，可能 LLM 未并行委派）"
            # 5. 无失败的 tool
            for e in events:
                if e["type"] == "tool_result" and e.get("success") is False:
                    assert False, f"tool failed: {e.get('tool')} — {e.get('content', '')[:100]}"
            # 6. 多线程：至少 2 个不同 thread_id（主线程 + 子 Agent）
            threads = set(e.get("thread_id") for e in events if e.get("thread_id"))
            assert len(threads) >= 2, f"只有 {len(threads)} 个 thread_id（预期 ≥2，子 Agent 应有独立线程）"
            # 7. llm_response 含计时
            llm_responses = [e for e in events if e["type"] == "llm_response"]
            for i, e in enumerate(llm_responses):
                assert e.get("duration_ms", 0) > 0, f"llm_response[{i}] duration_ms 缺失或为 0"
                assert e.get("ttft_ms", 0) > 0, f"llm_response[{i}] ttft_ms 缺失或为 0"

            # 8. meta.json 完整性
            assert_meta_present(mp)
            assert_meta_matches_events(jp, mp)

            # 9. meta total_duration_ms > 0
            meta = json.loads(mp.read_text())
            assert meta.get("total_duration_ms", 0) > 0, "meta.total_duration_ms 缺失或为 0"

            # 10. 大输出截断：至少有一个 tool_result 含截断标记，且有文件写入
            tool_results = [e for e in events if e["type"] == "tool_result"]
            truncated = [e for e in tool_results if "output truncated" in (e.get("content", "") or "")]
            assert len(truncated) >= 1, (
                f"无截断标记（tool_result 内容可能太小），共 {len(tool_results)} 个 tool_result"
            )
            store = Path.home() / "log" / "ahr" / "tool-output"
            if store.exists():
                txt_files = list(store.glob("*.txt"))
                assert len(txt_files) >= 1, f"tool-output 目录无截断文件"

        except AssertionError:
            _dump_debug(out, events, meta)
            raise
