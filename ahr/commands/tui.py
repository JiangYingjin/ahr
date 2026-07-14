"""ahr tui — TUI 已被归档到 ~/.cache/ahr/ahr-tui-archive.tar.gz。

如需使用：
  tar xzf ~/.cache/ahr/ahr-tui-archive.tar.gz -C ~/proj/ahr
  会恢复 ahr/tui/ 目录。"""


def cmd_tui():
    """启动 TUI 界面。"""
    import sys
    print("TUI has been archived.", file=sys.stderr)
    print("  tar xzf ~/.cache/ahr/ahr-tui-archive.tar.gz -C ~/proj/ahr", file=sys.stderr)
    raise SystemExit(1)
