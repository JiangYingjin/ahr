from textual.widgets import Static
from textual.reactive import reactive
from harness_tui.modes import AgentMode


class StatusBar(Static):
    mode = reactive(AgentMode.AGENT)
    total_tokens = reactive(0)
    step_count = reactive(0)
    elapsed = reactive(0.0)

    def __init__(self):
        super().__init__()
        self.can_focus = False

    def watch_mode(self):
        self._render()

    def watch_total_tokens(self):
        self._render()

    def watch_step_count(self):
        self._render()

    def watch_elapsed(self):
        self._render()

    def _render(self):
        lbl = self.mode.label()
        color = self.mode.color()
        parts = [
            f"[{color}]●[/] [bold {color}]{lbl}[/]",
            f"[dim]steps: {self.step_count}[/]",
            f"[dim]tokens: {self.total_tokens}[/]",
        ]
        if self.elapsed > 0:
            parts.append(f"[dim]⏱ {self.elapsed:.1f}s[/]")
        self.update("  |  ".join(parts))
