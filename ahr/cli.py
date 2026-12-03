"""ahr 的 CLI 入口点。"""

import argparse

from runtime.settings import load_env
from ahr.cmd_run import cmd_run
from ahr.cmd_ps import cmd_ps
from ahr.tui import repl as cmd_tui
from ahr.cmd_debug import cmd_debug
from ahr.cmd_stop import cmd_stop
from ahr.cmd_approval import cmd_approve, cmd_reject
from ahr.cmd_show import cmd_show
from ahr.cmd_evolve import cmd_evolve
from ahr.cmd_memory import cmd_memory
from ahr.cmd_export import cmd_export
from ahr.cmd_eval import cmd_eval


def main():
    load_env()                # 合并 config.json + .env 到 os.environ 并刷新 settings
    parser = argparse.ArgumentParser(description="Agent Harness Runtime")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="一次性任务执行")
    run_p.add_argument("task", nargs="?", default="", help="任务描述")
    run_p.add_argument("--resume", help="从运行目录恢复")
    run_p.add_argument("--fork", help="从运行目录分支")
    run_p.add_argument("--at", default="main:0", help="分支点 thread_id:seq（默认 main:0）")
    run_p.add_argument("--bg", action="store_true", help="后台运行")
    run_p.add_argument("--mode", choices=["yolo", "plan", "ask"], default="yolo",
                       help="yolo=全自动, plan=只读, ask=写/执行需确认")
    run_p.add_argument("--run-id", help="自定义运行 ID（默认自动生成 run-<timestamp>）")
    run_p.add_argument("--max-steps", type=int, help="最大 LLM 调用步数（默认 25，或被已采用的 harness 改动覆盖）")

    sub.add_parser("tui", help="交互式 REPL（类似 miniClaudeCode）")
    sub.add_parser("ps", help="列出运行中的运行并显示实时状态")

    approve_p = sub.add_parser("approve", help="批准/拒绝待处理的工具调用")
    approve_p.add_argument("run_id", help="运行目录名称")
    approve_p.add_argument("--id", help="索引或逗号分隔的索引")
    approve_p.add_argument("--feedback", help="可选的反馈消息")

    reject_p = sub.add_parser("reject", help="拒绝待处理的工具调用")
    reject_p.add_argument("run_id", help="运行目录名称")
    reject_p.add_argument("--id", help="索引或逗号分隔的索引")
    reject_p.add_argument("--feedback", help="可选的反馈消息")

    show_p = sub.add_parser("show", help="单个运行的详细信息")
    show_p.add_argument("run_id", help="运行目录名称")

    stop_p = sub.add_parser("stop", help="停止正在运行的运行")
    stop_p.add_argument("run_id", help="运行目录名称")

    debug_p = sub.add_parser("debug", help="检查运行时内部状态")
    debug_p.add_argument("sub", choices=["tools", "mcp", "model", "runtime", "config"], help="要检查的内容")

    evolve_p = sub.add_parser("evolve", help="Harness 自进化：失败分析 → 改动 → 对照 → 经验库")
    evolve_sub = evolve_p.add_subparsers(dest="evolve_command")

    evolve_analyze = evolve_sub.add_parser("analyze", help="从 run 的事件流提取失败信号")
    evolve_analyze.add_argument("run", help="run ID 或 events.jsonl 路径")
    evolve_analyze.add_argument("--max-steps", type=int, default=25, help="该 run 的 max_steps（默认 25）")

    evolve_propose = evolve_sub.add_parser("propose", help="生成最小改动提案")
    evolve_propose.add_argument("run", help="run ID 或 events.jsonl 路径")
    evolve_propose.add_argument("--domain", default="general", help="经验库 domain（默认 general）")
    evolve_propose.add_argument("--max-steps", type=int, default=25, help="该 run 的 max_steps（默认 25）")

    evolve_probe = evolve_sub.add_parser("probe", help="同一任务对照 baseline/candidate")
    evolve_probe.add_argument("proposal", help="proposal JSON 路径")
    evolve_probe.add_argument("--task", required=True, help="用于对照的任务描述")
    evolve_probe.add_argument("--baseline-run", help="dry-run 时可选的 baseline run 目录")
    evolve_probe.add_argument("--max-steps", type=int, default=25, help="baseline 的 max_steps（默认 25）")
    evolve_probe.add_argument("--repeats", type=int, default=1, help="baseline/candidate 各重复次数（建议 2）")
    evolve_probe.add_argument("--execute", action="store_true", help="真实执行（需要 LLM 配置；默认 dry-run）")

    evolve_replay = evolve_sub.add_parser("replay", help="历史轨迹回放，对比探索策略")
    evolve_replay.add_argument("runs", nargs="+", help="run ID 或 events.jsonl 路径（可多个）")
    evolve_replay.add_argument("--policies", default="fixed,conservative,aggressive",
                               help="逗号分隔的策略名（默认 fixed,conservative,aggressive）")
    evolve_replay.add_argument("--max-steps", type=int, default=25, help="该 run 的 max_steps（默认 25）")
    evolve_replay.add_argument("--json", action="store_true", help="输出结构化 JSON")

    evolve_ls = evolve_sub.add_parser("ls", help="查看经验库")
    evolve_ls.add_argument("--domain", help="按 domain 过滤")

    evolve_applied = evolve_sub.add_parser("applied", help="查看当前生效的 harness 改动")
    evolve_applied.add_argument("--domain", help="按 domain 过滤")

    evolve_rollback = evolve_sub.add_parser("rollback", help="回滚一条已采用改动（可恢复 skill 备份）")
    evolve_rollback.add_argument("change_id", help="改动 ID（如 chg-20261203-...）")

    eval_p = sub.add_parser("eval", help="任务集评测：断言判定 + 可溯源 markdown 报告")
    eval_p.add_argument("taskset", help="任务集路径（.toml / .json）")
    eval_p.add_argument("--repeats", type=int, help="覆盖任务自带的重复次数")
    eval_p.add_argument("--max-steps", type=int, help="覆盖任务自带的步数预算")
    eval_p.add_argument("--filter", help="只跑指定任务（逗号分隔）")
    eval_p.add_argument("--check-oracle", action="store_true",
                        help="只跑参考解验证任务可解（不调用 LLM）")
    eval_p.add_argument("--judge", action="store_true", help="启用 llm_judge 断言（非确定性）")
    eval_p.add_argument("--work-dir", help="工作区根目录（默认 ~/.ahr/eval/workspaces）")
    eval_p.add_argument("--out", help="markdown 报告输出路径")
    eval_p.add_argument("--json", action="store_true", help="输出结构化 JSON")

    memory_p = sub.add_parser("memory", help="文件式记忆：add/ls/show/rm/abstract")
    memory_sub = memory_p.add_subparsers(dest="memory_command")
    memory_add = memory_sub.add_parser("add", help="新增一条记忆")
    memory_add.add_argument("--name", required=True, help="记忆名（唯一）")
    memory_add.add_argument("--description", required=True, help="一句话摘要（L0 用）")
    memory_add.add_argument("--body", required=True, help="正文（L2）")
    memory_add.add_argument("--domain", default="general")
    memory_add.add_argument("--confidence", default="medium", choices=["low", "medium", "high"])
    memory_ls = memory_sub.add_parser("ls", help="列出记忆")
    memory_ls.add_argument("--domain", default="general")
    memory_show = memory_sub.add_parser("show", help="查看单条记忆")
    memory_show.add_argument("name")
    memory_show.add_argument("--domain", default="general")
    memory_rm = memory_sub.add_parser("rm", help="删除单条记忆")
    memory_rm.add_argument("name")
    memory_rm.add_argument("--domain", default="general")
    memory_abs = memory_sub.add_parser("abstract", help="打印 L0 摘要（可注入 prompt 的文本）")
    memory_abs.add_argument("--domain", default="general")
    memory_extract = memory_sub.add_parser("extract", help="从 run 事件提取显式偏好")
    memory_extract.add_argument("run", help="run ID 或 events.jsonl 路径")
    memory_extract.add_argument("--domain", default="general")

    export_p = sub.add_parser("export", help="导出 run 到外部观测平台（默认 dry-run）")
    export_sub = export_p.add_subparsers(dest="export_command")
    export_lf = export_sub.add_parser("langfuse", help="导出到 Langfuse ingestion API")
    export_lf.add_argument("run", help="run ID 或 events.jsonl 路径")
    export_lf.add_argument("--send", action="store_true", help="真实发送（默认 dry-run）")

    sub.add_parser("help", help="显示帮助信息", add_help=False)

    args = parser.parse_args()
    try:
        if args.command == "run":
            cmd_run(args)
        elif args.command in ("tui", None):
            cmd_tui()
        elif args.command in ("help", "?"):
            parser.print_help()
        elif args.command == "ps":
            cmd_ps(args)
        elif args.command == "approve":
            cmd_approve(args)
        elif args.command == "reject":
            cmd_reject(args)
        elif args.command == "show":
            cmd_show(args)
        elif args.command == "stop":
            cmd_stop(args)
        elif args.command == "debug":
            cmd_debug(args)
        elif args.command == "evolve":
            cmd_evolve(args)
        elif args.command == "memory":
            cmd_memory(args)
        elif args.command == "export":
            cmd_export(args)
        elif args.command == "eval":
            cmd_eval(args)
        else:
            parser.print_help()
    except Exception as exc:
        print(f"  Error: {exc}")
        if "OPENAI_API_KEY" in str(exc) or "MODEL_NAME" in str(exc):
            print("  Hint: create a .env file with OPENAI_API_KEY, OPENAI_API_BASE, MODEL_NAME")


if __name__ == "__main__":
    main()
