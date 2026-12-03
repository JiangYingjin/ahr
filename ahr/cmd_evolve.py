"""ahr evolve — Harness 自进化闭环的命令行入口。

子命令：
  analyze  从 run 的事件流提取失败信号
  propose  生成最小改动提案并保存快照
  probe    同任务对照（默认 dry-run，--execute 才真实调用 LLM）
  replay   历史轨迹回放，对比不同探索策略
  ls       查看经验库
"""
from __future__ import annotations

import json
from argparse import Namespace
from datetime import datetime
from pathlib import Path

from runtime.events.recorder import load_events
from runtime.events.store import resolve_run_dir
from runtime.evolve.models import ExperienceEntry, FailureSignal
from runtime.evolve.policy import available_policies, build_policy
from runtime.evolve.probe import probe_dry_run, probe_execute
from runtime.evolve.propose import propose_change, summarize_signals
from runtime.evolve.replay import compare, compare_structured
from runtime.evolve.signals import analyze_events
from runtime.evolve.store import (
    append_entry, load_entries, load_proposal, save_proposal, summarize_for_prompt,
)


def _events_path(run: str) -> Path:
    """把 run_id 或目录解析为 events.jsonl；找不到直接报错。"""
    direct = Path(run)
    if direct.is_file():
        return direct
    run_dir = resolve_run_dir(run)
    if run_dir is None:
        raise FileNotFoundError(f"run not found: {run}")
    path = run_dir / "events.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"events.jsonl not found in {run_dir}")
    return path


def _signals_for(run: str, max_steps: int) -> list[FailureSignal]:
    path = _events_path(run)
    run_id = path.parent.name
    return analyze_events(load_events(str(path)), run_id=run_id, max_steps=max_steps)


def _print_signals(signals: list[FailureSignal]) -> None:
    if not signals:
        print("无失败信号")
        return
    print(f"信号 {len(signals)} 条（{summarize_signals(signals)}）:")
    for s in signals:
        tool = f" tool={s.tool}" if s.tool else ""
        print(f"  - {s.kind} step={s.step}{tool}: {s.detail[:160]}")


def cmd_evolve(args: Namespace) -> None:
    sub = getattr(args, "evolve_command", None)
    if sub == "analyze":
        _print_signals(_signals_for(args.run, args.max_steps))
        return

    if sub == "propose":
        signals = _signals_for(args.run, args.max_steps)
        if not signals:
            print("无失败信号，跳过提案")
            return
        change = propose_change(signals, domain=args.domain, max_steps=args.max_steps)
        if change is None:
            print("当前信号没有匹配的模板")
            return
        path = save_proposal(change)
        print(json.dumps(change.to_dict(), ensure_ascii=False, indent=2))
        print(f"\nproposal: {path}")
        return

    if sub == "probe":
        change = load_proposal(args.proposal)
        if args.execute:
            result = probe_execute(args.task, change, max_steps=args.max_steps, repeats=args.repeats)
            entry = ExperienceEntry(
                ts=datetime.now().astimezone().isoformat(),
                domain=change.domain,
                change=change,
                probe=result,
                lesson=(
                    f"采用 {change.target}/{change.op} 改动：{result.evidence}"
                    if result.adopted else
                    f"拒绝 {change.target}/{change.op} 改动：{result.evidence}"
                ),
            )
            path = append_entry(entry)
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            print(f"\nlibrary: {path}")
        else:
            result = probe_dry_run(args.task, change, baseline_run_dir=args.baseline_run, max_steps=args.max_steps)
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            print("\n(dry-run：未调用 LLM，未写入经验库；加 --execute 做真实对照)")
        return

    if sub == "replay":
        names = [n.strip() for n in args.policies.split(",") if n.strip()]
        try:
            policies = [build_policy(n) for n in names]
        except ValueError as exc:
            print(f"  Error: {exc}；可用: {', '.join(available_policies())}")
            return
        paths = [str(_events_path(r)) for r in args.runs]
        if args.json:
            print(json.dumps(compare_structured(policies, paths, args.max_steps),
                             ensure_ascii=False, indent=2))
        else:
            print(compare(policies, paths, args.max_steps))
        return

    if sub == "ls":
        entries = load_entries(domain=args.domain)
        if not entries:
            print("经验库为空")
            return
        for e in entries:
            mark = "✓" if e.probe.adopted else "✗"
            print(f"{mark} [{e.domain}] {e.change.target}/{e.change.op}  {e.lesson}")
        summary = summarize_for_prompt(args.domain) if args.domain else ""
        if summary:
            print("\n可注入摘要:\n" + summary)
        return

    if sub == "applied":
        from runtime.evolve.apply import current_applied
        records = current_applied(domain=args.domain)
        if not records:
            print("没有生效中的改动")
            return
        for r in records:
            text = str(r.get("text", "")).replace("\n", " ")[:120]
            budget = f" max_steps={r['max_steps']}" if r.get("max_steps") else ""
            print(f"✓ {r['change_id']} [{r.get('domain', '-')}] {r.get('target', '?')}{budget}  {text}")
        return

    if sub == "rollback":
        from runtime.evolve.apply import rollback
        try:
            entry = rollback(args.change_id)
        except KeyError as exc:
            print(f"  Error: {exc}")
            return
        print(json.dumps(entry, ensure_ascii=False, indent=2))
        return

    print("用法: ahr evolve {analyze|propose|probe|replay|ls|applied|rollback} ...")