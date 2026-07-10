from textual.widgets import Static
from textual.reactive import reactive
from harness_tui.modes import AgentMode


class Sidebar(Static):
    visible_panel = reactive("sessions")

    def __init__(self):
        super().__init__()
        self.can_focus = False

    def watch_visible_panel(self):
        self._render()

    def set_panel(self, panel: str):
        self.visible_panel = panel

    def _render(self):
        lines = []
        lines.append("[bold]📋 Sessions[/]")
        lines.append("  [dim]├─ current session[/]")
        lines.append("  [dim]└─ prev session 1[/]")
        lines.append("")
        lines.append("[bold]🔧 Tool Trace[/]")
        lines.append("  [dim](run a task to see trace)[/]")
        lines.append("")
        lines.append("[bold]📊 System[/]")
        lines.append("  [dim]Steps: 0[/]")
        lines.append("  [dim]Tokens: 0[/]")
        self.update("\n".join(lines))
