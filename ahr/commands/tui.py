"""ahr tui — TUI 已被归档。

如需使用，解压 /tmp/ahr-tui-archive.tar.gz 到项目根。"""


def cmd_tui():
    """启动 TUI 界面。"""
    import sys
    print("TUI has been archived. Restore from /tmp/ahr-tui-archive.tar.gz", file=sys.stderr)
    print("  cd /opt/ahr && tar xzf /tmp/ahr-tui-archive.tar.gz", file=sys.stderr)
    raise SystemExit(1)
