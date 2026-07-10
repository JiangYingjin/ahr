from textual.app import App
from harness_tui.screens.chat import ChatScreen


class HarnessTUI(App):
    TITLE = "Agent Harness Runtime"
    CSS = """
    Screen {
        layout: grid;
        grid-size: 2 5;
        grid-rows: auto 1fr auto;
        grid-columns: 1fr auto;
    }

    Header {
        column-span: 2;
        height: 1;
        background: $surface;
        color: $text;
        padding: 0 1;
    }

    #transcript {
        row-span: 3;
        height: 100%;
        border: solid $primary;
        padding: 0 1;
    }

    Sidebar {
        row-span: 3;
        width: 28;
        height: 100%;
        border: solid $secondary;
        padding: 0 1;
    }

    Composer {
        column-span: 2;
        height: 3;
        dock: bottom;
    }

    StatusBar {
        column-span: 2;
        height: 1;
        background: $surface;
        color: $text;
        padding: 0 1;
    }
    """

    def __init__(self, runtime=None):
        super().__init__()
        self.runtime = runtime

    def on_mount(self):
        self.push_screen(ChatScreen(runtime=self.runtime))
