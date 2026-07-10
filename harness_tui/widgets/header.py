from textual.widgets import Static
from textual.reactive import reactive
from harness_tui.modes import AgentMode


class Header(Static):
    mode = reactive(AgentMode.AGENT)
    model_name = reactive("—")
    context_pct = reactive(0)

    def __init__(self):
        super().__init__()
        self.can_focus = False

    def watch_mode(self):
        self._render()

    def watch_model_name(self):
        self._render()

    def watch_context_pct(self):
        self._render()

    def _render(self):
        lbl = self.mode.label()
        color = self.mode.color()
        ctx = f"{self.context_pct}%"
        self.update(
            f" [bold]⚡ Agent Harness[/]  "
            f"[bold {color}][{lbl}][/]  "
            f"[dim]{self.model_name}[/]  "
            f"[dim]{ctx} ctx[/]"
        )
