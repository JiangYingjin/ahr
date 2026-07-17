"""ahr ps — 列出活跃和已完成的运行。"""

from runtime.settings import settings
from runtime.events.store import read_meta, read_status, count_events


def cmd_ps(args):
    runs_dir = settings.log_dir
    if not runs_dir.exists():
        print("  (no runs)")
        return
    dirs = sorted(runs_dir.iterdir(), reverse=True)
    if not dirs:
        print("  (no runs)")
        return
    print(f"  {'PID':>7}  {'RUN':32s}  {'STATUS':20s}  {'EVENTS':>6}  {'TOKENS':>9}  {'TOOLS':>4}")
    print(f"  {'─'*7}  {'─'*32}  {'─'*20}  {'─'*6}  {'─'*9}  {'─'*4}")
    for d in dirs[:20]:
        if not d.is_dir():
            continue
        meta = read_meta(d)
        status, tokens, tools, _ = read_status(d)
        pid = meta.get("pid", "?")
        ec = count_events(d)
        print(f"  {str(pid):>7}  {d.name:32s}  {status:20s}  {ec:>6}  {tokens:>9,}  {tools:>4}")
    if len(dirs) > 20:
        print(f"  ... ({len(dirs) - 20} more)")
