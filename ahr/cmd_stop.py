"""ahr stop — CLI 停止入口。"""

from runtime.events.runs import stop_session


def cmd_stop(args):
    stop_session(args.run_id, verbose=True)
