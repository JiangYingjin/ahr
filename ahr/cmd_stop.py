"""ahr stop — CLI 停止入口。"""

from runtime.events.runs import stop_session
from runtime.events.store import resolve_run_dir


def cmd_stop(args):
    run_dir = resolve_run_dir(args.run_id)
    if not run_dir:
        print(f"  Error: run '{args.run_id}' not found")
        return
    stop_session(run_dir, verbose=True)
