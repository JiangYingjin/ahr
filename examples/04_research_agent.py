#!/usr/bin/env python3
"""Research Agent — end-to-end demo of Agent Harness Runtime.

This agent demonstrates:
  1. Multi-step planning: search → analyze → write → report
  2. Tool orchestration: web_search + file_ops + code_exec
  3. Sandbox isolation for code execution
  4. Evaluator feedback loop for quality

Usage:
  python3 examples/04_research_agent.py --topic "2026 LLM Agent frameworks comparison"
"""

import asyncio
import argparse
from harness.llm import get_llm
from harness.core.agent import AgentRuntime
from harness.tools.registry import ToolRegistry
from harness.tools.builtin.file_ops import read_file, write_file, list_directory
from harness.tools.builtin.code_exec import run_python
from harness.context.manager import ContextManager
from harness.eval.judge import LLMAsJudge


async def run_research(topic: str, judge_mode: bool = False):
    registry = ToolRegistry()
    registry.register_all([read_file, write_file, list_directory, run_python])

    llm = get_llm(temperature=0.3)
    ctx = ContextManager()

    runtime = AgentRuntime(
        tools=registry.list_tools(),
        llm=llm,
        context_manager=ctx,
        system_prompt=(
            "You are a Research Agent. Follow this plan for each task:\n"
            "1. Search the web for information\n"
            "2. Analyze and synthesize findings\n"
            "3. Write structured report files\n"
            "4. Generate data analysis if applicable\n"
            "Keep track of files you create. Report progress at each step."
        ),
    )

    task = f"Research the following topic: {topic}\n\n"
    task += "1. First, list the workspace directory\n"
    task += "2. Write a research plan to plan.md\n"
    task += "3. Create an analysis file findings.md with key insights\n"
    task += "4. Write a Python script to analyze word count in findings.md\n"
    task += "5. List the directory to confirm all files were created\n"
    task += "6. Read findings.md and plan.md to verify content"

    print(f"Research Agent investigating: {topic}")
    print("=" * 60)

    result = await runtime.ainvoke(task, recursion_limit=50)

    print("\n" + "=" * 60)
    print(f"Steps: {result['step_count']}")
    print(f"Tokens: {result['total_tokens']}")
    print(f"Files created: {len(result.get('tool_results', []))} tool calls")

    if judge_mode:
        print("\n--- LLM-as-Judge Evaluation ---")
        judge_llm = get_llm(temperature=0)
        judge = LLMAsJudge(judge_llm)
        trajectory = [{"step": r["tool"], "result": r["content"][:200]} for r in result.get("tool_results", [])]
        score = await judge.score_trajectory(
            task=f"Research: {topic}",
            trajectory=trajectory,
            expected=f"A structured report on {topic} with written files",
        )
        print(f"Completion Score: {score.get('completion', '?')}/10")
        print(f"Efficiency Score: {score.get('tool_efficiency', '?')}/10")
        print(f"Reasoning Score:  {score.get('reasoning_quality', '?')}/10")
        print(f"Explanation: {score.get('explanation', 'N/A')[:300]}")


def main():
    parser = argparse.ArgumentParser(description="Research Agent Demo")
    parser.add_argument("--topic", default="AI Agent frameworks comparison 2026")
    parser.add_argument("--judge", action="store_true", help="Enable LLM-as-Judge evaluation")
    args = parser.parse_args()
    asyncio.run(run_research(args.topic, judge_mode=args.judge))


if __name__ == "__main__":
    main()
