"""ahr eval — 任务集评测入口。

用法：
  ahr eval tasksets/l0-dev.toml                 # 真实执行（需要 LLM 配置）
  ahr eval tasksets/l0-dev.toml --check-oracle  # 只验证任务可解，不调用 LLM
  ahr eval tasksets/l0-holdout.toml --repeats 3 --out report.md
"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from runtime.eval.runner import check_oracles, run_taskset
from runtime.eval.taskset import Assertion, TasksetError, load_taskset


def _make_judge() -> object:
    """可选的 LLM judge：只在显式 --judge 时启用，判定结果不具确定性。"""
    import asyncio

    from runtime.core.llm import get_llm
    from runtime.core.types import UserMessage

    llm = get_llm()

    def judge(assertion: Assertion, workspace: Path) -> tuple[bool, str]:
        target = workspace / assertion.path if assertion.path else workspace
        if target.is_file():
            material = target.read_text(encoding="utf-8", errors="replace")[:4000]
        elif target.is_dir():
            material = "\n".join(sorted(p.name for p in target.iterdir()))[:2000]
        else:
            material = f"(missing: {target})"
        prompt = (
            "You are grading a task artifact. Answer with YES or NO on the first line, "
            "then one short reason.\n\n"
            f"Criteria: {assertion.criteria}\n\nArtifact:\n{material}"
        )

        async def ask() -> str:
            text = ""
            async for chunk in llm.astream([UserMessage(content=prompt)]):
                text += chunk.content or ""
            return text

        answer = asyncio.run(ask()).strip()
        ok = answer.upper().startswith("YES")
        return ok, answer[:300]

    return judge


def cmd_eval(args: Namespace) -> None:
    try:
        taskset = load_taskset(args.taskset)
    except TasksetError as exc:
        print(f"  Error: {exc}")
        return

    if args.check_oracle:
        rows = check_oracles(taskset)
        print(f"oracle check — {taskset.name} ({taskset.split}), {len(rows)} tasks\n")
        for name, ok, detail in rows:
            print(f"  {'✓' if ok else '✗'} {name}: {detail}")
        failed = [r for r in rows if not r[1]]
        print(f"\n{len(rows) - len(failed)}/{len(rows)} tasks solvable")
        if failed:
            raise SystemExit(1)
        return

    task_names = None
    if args.filter:
        task_names = [n.strip() for n in args.filter.split(",") if n.strip()]
    judge = _make_judge() if args.judge else None
    report = run_taskset(
        taskset,
        repeats=args.repeats,
        max_steps=args.max_steps,
        judge=judge,
        task_names=task_names,
        work_root=Path(args.work_dir) if args.work_dir else None,
        progress=lambda msg: print(msg),
    )

    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        markdown = report.to_markdown()
        print("\n" + markdown)
        if args.out:
            Path(args.out).write_text(markdown, encoding="utf-8")
            print(f"report: {args.out}")