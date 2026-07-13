"""评测报告生成：Markdown 和 JSON 格式。"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional


def generate_report(
    results: dict,
    baseline: Optional[dict] = None,
    output_path: Optional[str] = None,
) -> str:
    """生成 Markdown 格式的评测报告。"""
    lines = []
    lines.append("# Agent Harness Runtime — 评测报告")
    lines.append(f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"> 模式: {results.get('mode', '?')}")
    lines.append(f"> 测试用例数: {results.get('total', 0)}")
    lines.append("")

    lines.append("## 总体指标\n")
    lines.append(f"| 指标 | 值 |")
    lines.append(f"|------|-----|")
    lines.append(f"| 完成率 | {results.get('completion_rate', 0)}% |")
    lines.append(f"| 平均延迟 | {results.get('avg_latency_ms', 0)}ms |")
    lines.append(f"| P95 延迟 | {results.get('p95_latency_ms', 0)}ms |")
    lines.append(f"| 平均步数 | {results.get('avg_steps', 0)} |")
    lines.append(f"| Token 消耗 | {results.get('total_tokens', 0)} |")
    lines.append(f"| 通过 | {results.get('passed', 0)} / {results.get('total', 0)} |")

    if baseline:
        lines.append("\n## 对比 Baseline\n")
        lines.append(f"| 指标 | Baseline | Current | 变化 |")
        lines.append(f"|------|----------|---------|------|")
        for key, label in [
            ("completion_rate", "完成率"),
            ("avg_latency_ms", "平均延迟"),
            ("p95_latency_ms", "P95 延迟"),
            ("avg_steps", "平均步数"),
            ("total_tokens", "Token 消耗"),
        ]:
            b = baseline.get(key, 0)
            c = results.get(key, 0)
            suffix = "%" if "rate" in key else ""
            if b:
                diff = c - b
                pct = diff / b * 100
                arrow = "↑" if diff > 0 and key != "completion_rate" else "↓"
                change = f"{arrow} {abs(pct):.1f}%"
            else:
                change = "—"
            lines.append(f"| {label} | {b}{suffix} | {c}{suffix} | {change} |")

    bad = results.get("bad_cases", [])
    if bad:
        lines.append(f"\n## Bad Cases ({len(bad)})\n")
        for i, case in enumerate(bad, 1):
            lines.append(f"### {i}. {case.get('task', '?')}")
            lines.append(f"- 延迟: {case.get('latency_ms', '?')}ms")
            lines.append(f"- 步数: {case.get('steps', '?')}")
            if case.get("error"):
                lines.append(f"- 错误: {case['error']}")

    report = "\n".join(lines)
    if output_path:
        Path(output_path).write_text(report)
    return report


def generate_json_report(
    results: dict,
    baseline: Optional[dict] = None,
    output_path: Optional[str] = None,
) -> dict:
    """生成 JSON 格式的评测报告。"""
    report = {
        "timestamp": datetime.now().isoformat(),
        "mode": results.get("mode"),
        "metrics": {
            "completion_rate": results.get("completion_rate"),
            "avg_latency_ms": results.get("avg_latency_ms"),
            "p95_latency_ms": results.get("p95_latency_ms"),
            "avg_steps": results.get("avg_steps"),
            "total_tokens": results.get("total_tokens"),
        },
        "passed": results.get("passed"),
        "total": results.get("total"),
        "failed": results.get("failed"),
        "bad_cases": results.get("bad_cases", []),
    }
    if baseline:
        diff = {}
        for key in ["completion_rate", "avg_latency_ms", "p95_latency_ms", "avg_steps", "total_tokens"]:
            b = baseline.get(key, 0)
            c = results.get(key, 0)
            diff[key] = {"baseline": b, "current": c, "delta": c - b, "delta_pct": round((c - b) / b * 100, 1) if b else None}
        report["comparison"] = diff
    if output_path:
        Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report
