"""ahr tui — thin wrapper around HarnessTUI (frozen)."""


def cmd_tui():
    from ahr.tui.app import HarnessTUI
    app = HarnessTUI()
    app.run()
