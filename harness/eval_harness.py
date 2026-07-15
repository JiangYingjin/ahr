"""评测系统：运行器 + LLM Judge + 测试套件。"""

import json
import time

from harness.core.types import HumanMessage


class EvalRunner:
    def __init__(self, agent, test_suite: list[dict]):
        self.agent = agent
        self.test_suite = test_suite

    async def run_suite(self) -> dict:
        results = []
        for case in self.test_suite:
            start = time.time()
            task = case.get("input", case.get("name", "test"))
            try:
                state = await self.agent.ainvoke(task, recursion_limit=case.get("max_steps", 5))
                latency = time.time() - start
                passed = self._check(state, case)
                results.append({"task": case["name"], "passed": passed,
                                "latency_ms": round(latency * 1000, 1),
                                "steps": state.get("step_count", 0),
                                "tokens": state.get("total_tokens", 0), "error": None})
            except Exception as e:
                results.append({"task": case["name"], "passed": False,
                                "latency_ms": round((time.time() - start) * 1000, 1),
                                "steps": -1, "tokens": -1, "error": str(e)})
        return self._aggregate(results)

    def _check(self, state: dict, case: dict) -> bool:
        expected = case.get("expected", "")
        if not expected:
            return True
        last = state["messages"][-1]
        return expected.lower() in (last.content if hasattr(last, "content") else str(last)).lower()

    def _aggregate(self, results: list[dict]) -> dict:
        passed = [r for r in results if r["passed"]]
        lats = sorted(r["latency_ms"] for r in results if r["latency_ms"] > 0)
        n = len(results)
        return {"total": n, "passed": len(passed), "failed": n - len(passed),
                "completion_rate": round(len(passed) / n * 100, 1) if n else 0,
                "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0,
                "p95_latency_ms": round(lats[int(len(lats) * 0.95)], 1) if lats else 0,
                "avg_steps": round(sum(r["steps"] for r in results if r["steps"] > 0) / n, 1) if n else 0,
                "total_tokens": sum(r["tokens"] for r in results if r["tokens"] > 0),
                "bad_cases": [r for r in results if not r["passed"]]}


class LLMAsJudge:
    def __init__(self, llm):
        self.judge = llm

    async def score_trajectory(self, task: str, trajectory: list[dict], expected: str) -> dict:
        prompt = f"""You are an expert agent evaluator. Score the agent's performance.
TASK: {task}
EXPECTED RESULT: {expected}
AGENT TRAJECTORY:
{json.dumps(trajectory, indent=2)}
Rate each dimension 1-10 and provide a brief explanation.
Output ONLY valid JSON:
{{"completion": <int>, "tool_efficiency": <int>, "reasoning_quality": <int>, "explanation": "<str>"}}"""
        response = await self.judge.ainvoke([HumanMessage(content=prompt)])
        content = (response.content or "").strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
        try:
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError):
            return {"completion": 5, "tool_efficiency": 5, "reasoning_quality": 5, "explanation": "Failed to parse"}

    def score_trajectory_sync(self, task: str, trajectory: list[dict], expected: str) -> dict:
        prompt = f"""You are an expert agent evaluator. Score the agent's performance.
TASK: {task}
EXPECTED RESULT: {expected}
AGENT TRAJECTORY:
{json.dumps(trajectory, indent=2)}
Rate each dimension 1-10 and provide a brief explanation.
Output ONLY valid JSON:
{{"completion": <int>, "tool_efficiency": <int>, "reasoning_quality": <int>, "explanation": "<str>"}}"""
        response = self.judge.invoke([HumanMessage(content=prompt)])
        content = (response.content or "").strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
        try:
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError):
            return {"completion": 5, "tool_efficiency": 5, "reasoning_quality": 5, "explanation": "Failed to parse"}


def create_full_test_suite() -> list[dict]:
    return [
        {"name": "file_write_simple", "input": "Write a file called test.txt with content 'hello world'", "expected": "written", "max_steps": 10},
        {"name": "file_read", "input": "Write a file called data.txt with content 'test data', then read it", "expected": "data.txt", "max_steps": 10},
        {"name": "code_exec_simple", "input": "Run Python code: print(sum(range(10)))", "expected": "45", "max_steps": 8},
        {"name": "code_exec_fib", "input": "Run Python to compute the 10th Fibonacci number", "expected": "55", "max_steps": 8},
        {"name": "multi_file_ops", "input": "Create two files: a.txt with 'aaa' and b.txt with 'bbb', then list directory", "expected": "b.txt", "max_steps": 15},
        {"name": "multi_step_reasoning", "input": "Write input.csv with 'a,1\\nb,2\\nc,3', then run Python to read and sum the numbers", "expected": "6", "max_steps": 18},
        {"name": "long_task_chain", "input": "Create step1.py with 'x=1', step2.py with 'y=2', step3.py with 'print(x+y)'. Then run step3.py", "expected": "3", "max_steps": 25},
    ]
