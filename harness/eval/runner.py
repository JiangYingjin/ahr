"""评测运行器：执行测试用例并聚合评测指标。"""

from dataclasses import dataclass, field
import time
import json
from typing import Any


@dataclass
class EvalMetrics:
    """评测指标数据结构。"""
    task_completion_rate: float = 0.0
    tool_call_accuracy: float = 0.0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    avg_steps: float = 0.0
    total_tokens: int = 0
    cost_usd: float = 0.0
    num_tasks: int = 0
    bad_cases: list[dict] = field(default_factory=list)


class EvalRunner:
    """执行测试用例并收集评测指标。"""

    def __init__(self, agent, test_suite: list[dict]):
        """初始化评测运行器。"""
        self.agent = agent
        self.test_suite = test_suite

    async def run_suite(self) -> dict:
        """异步运行整个测试套件。"""
        results = []
        for case in self.test_suite:
            start = time.time()
            task = case.get("input", case.get("name", "test"))
            try:
                final_state = await self.agent.ainvoke(
                    task,
                    recursion_limit=case.get("max_steps", 5),
                )
                latency = time.time() - start
                passed = self._check_pass(final_state, case)
                results.append({
                    "task": case["name"],
                    "passed": passed,
                    "latency_ms": round(latency * 1000, 1),
                    "steps": final_state.get("step_count", 0),
                    "tokens": final_state.get("total_tokens", 0),
                    "error": None,
                })
            except Exception as e:
                latency = time.time() - start
                results.append({
                    "task": case["name"],
                    "passed": False,
                    "latency_ms": round(latency * 1000, 1),
                    "steps": -1,
                    "tokens": -1,
                    "error": str(e),
                })

        return self._aggregate(results)

    def _check_pass(self, state: dict, case: dict) -> bool:
        """检查 Agent 输出是否与预期匹配。"""
        expected = case.get("expected", "")
        if not expected:
            return True
        last_msg = state["messages"][-1]
        content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        return expected.lower() in content.lower()

    def _aggregate(self, results: list[dict]) -> dict:
        """聚合所有测试结果为汇总指标。"""
        passed = [r for r in results if r["passed"]]
        failed = [r for r in results if not r["passed"]]
        latencies = [r["latency_ms"] for r in results if r["latency_ms"] > 0]
        latencies.sort()

        n = len(results)
        return {
            "total": n,
            "passed": len(passed),
            "failed": len(failed),
            "completion_rate": round(len(passed) / n * 100, 1) if n else 0,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0,
            "p95_latency_ms": round(latencies[int(len(latencies) * 0.95)], 1) if latencies else 0,
            "avg_steps": round(sum(r["steps"] for r in results if r["steps"] > 0) / n, 1) if n else 0,
            "total_tokens": sum(r["tokens"] for r in results if r["tokens"] > 0),
            "bad_cases": [r for r in failed],
        }
