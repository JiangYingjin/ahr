"""HarnessTUI — Agent Harness Runtime 的终端界面入口。"""

from textual.app import App
from textual.binding import Binding
from ahr.tui.screens.chat import ChatScreen


class HarnessTUI(App):
    """Agent Harness Runtime 的 Textual 终端主应用。"""
    TITLE = "Agent Harness Runtime"
    CSS = """
    Screen {
        layout: vertical;
    }

    #top-bar {
        height: 1;
        background: $surface;
        padding: 0 1;
        dock: top;
    }

    #main-area {
        layout: horizontal;
        height: 1fr;
    }

    #message-log {
        width: 1fr;
        height: 100%;
        padding: 0 1;
        overflow-y: auto;
    }

    #message-log > Static, #message-log > TextArea {
        margin: 0 0 1 0;
    }

    #message-log TextArea {
        min-height: 1;
        height: auto;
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
        height: auto;
        min-height: 3;
        padding: 0 1;
        layout: vertical;
    }

    #input-area {
        height: 1;
        border: none;
        padding: 0;
    }

    #input-area:focus {
        border: none;
    }

    #composer-hint {
        height: 1;
        color: $text;
    }

    #status-bar {
        height: 1;
        background: $surface;
        padding: 0 1;
        dock: bottom;
    }
    """

    BINDINGS = [
        Binding("ctrl+s", "toggle_sidebar", "Sidebar"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, runtime=None):
        """初始化应用，可选传入已有的 Runtime 实例。"""
        super().__init__()
        self.runtime = runtime

    def on_mount(self):
        """应用挂载时立即推入聊天屏幕。"""
        self.push_screen(ChatScreen(runtime=self.runtime))

    def action_toggle_sidebar(self):
        """切换侧边栏显示/隐藏。"""
        screen = self.screen
        if hasattr(screen, "toggle_sidebar"):
            screen.toggle_sidebar()
