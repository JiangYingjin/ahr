"""基于 LLM 的评测裁判：使用大模型对 Agent 轨迹打分。"""

import json
from typing import Any

from harness.core.types import HumanMessage


class LLMAsJudge:
    """使用大模型作为裁判，对 Agent 执行轨迹进行评分。"""

    def __init__(self, llm: Any):
        """初始化裁判。"""
        self.judge = llm

    async def score_trajectory(
        self,
        task: str,
        trajectory: list[dict],
        expected: str,
    ) -> dict:
        """异步评分：完成度、工具效率、推理质量。"""
        prompt = f"""You are an expert agent evaluator. Score the agent's performance.

TASK: {task}
EXPECTED RESULT: {expected}

AGENT TRAJECTORY:
{json.dumps(trajectory, indent=2)}

Rate each dimension 1-10 and provide a brief explanation.
Output ONLY valid JSON:
{{
    "completion": <int>,
    "tool_efficiency": <int>,
    "reasoning_quality": <int>,
    "explanation": "<str>"
}}"""
        response = await self.judge.ainvoke([HumanMessage(content=prompt)])
        try:
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError):
            return {
                "completion": 5,
                "tool_efficiency": 5,
                "reasoning_quality": 5,
                "explanation": "Failed to parse judge output",
            }

    def score_trajectory_sync(
        self,
        task: str,
        trajectory: list[dict],
        expected: str,
    ) -> dict:
        """同步评分：完成度、工具效率、推理质量。"""
        prompt = f"""You are an expert agent evaluator. Score the agent's performance.

TASK: {task}
EXPECTED RESULT: {expected}

AGENT TRAJECTORY:
{json.dumps(trajectory, indent=2)}

Rate each dimension 1-10 and provide a brief explanation.
Output ONLY valid JSON:
{{
    "completion": <int>,
    "tool_efficiency": <int>,
    "reasoning_quality": <int>,
    "explanation": "<str>"
}}"""
        response = self.judge.invoke([HumanMessage(content=prompt)])
        try:
            content = response.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError):
            return {
                "completion": 5,
                "tool_efficiency": 5,
                "reasoning_quality": 5,
                "explanation": "Failed to parse judge output",
            }
