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
    run_p.add_argument("--max-steps", type=int, default=25, help="最大 LLM 调用步数（默认 25）")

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
        else:
            parser.print_help()
    except Exception as exc:
        print(f"  Error: {exc}")
        if "OPENAI_API_KEY" in str(exc) or "MODEL_NAME" in str(exc):
            print("  Hint: create a .env file with OPENAI_API_KEY, OPENAI_API_BASE, MODEL_NAME")


if __name__ == "__main__":
    main()
