"""ahr tui — TUI 的薄包装层（功能已冻结）。"""


def cmd_tui():
    """启动 TUI 界面。"""
    from ahr.tui.app import HarnessTUI
    app = HarnessTUI()
    app.run()
