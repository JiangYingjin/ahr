import json
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.language_models import BaseChatModel


class LLMAsJudge:
    def __init__(self, llm: BaseChatModel):
        self.judge = llm

    async def score_trajectory(
        self,
        task: str,
        trajectory: list[dict],
        expected: str,
    ) -> dict:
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
