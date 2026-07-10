from textual.app import App
from textual.binding import Binding
from harness_tui.screens.chat import ChatScreen


class HarnessTUI(App):
    TITLE = "Agent Harness Runtime"
    CSS = """
    Screen {
        layout: vertical;
    }

    #top-bar {
        height: 1;
        background: $surface;
        padding: 0 1;
    }

    #main-area {
        layout: horizontal;
        height: 1fr;
    }

    #transcript {
        width: 1fr;
        height: 1fr;
        border: solid $primary;
        padding: 0 1;
    }

    #streaming-output {
        width: 1fr;
        height: auto;
        max-height: 8;
        padding: 0 1;
        background: $surface;
        overflow-y: auto;
    }

    #sidebar {
        width: 28;
        height: 100%;
        border: solid $secondary;
        padding: 0 1;
        display: block;
    }

    #sidebar.hidden {
        display: none;
    }

    #composer {
        height: 3;
    }

    #bottom-bar {
        height: 1;
        background: $surface;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+s", "toggle_sidebar", "Sidebar"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, runtime=None):
        super().__init__()
        self.runtime = runtime

    def on_mount(self):
        self.push_screen(ChatScreen(runtime=self.runtime))

    def action_toggle_sidebar(self):
        screen = self.screen
        if hasattr(screen, "toggle_sidebar"):
            screen.toggle_sidebar()
