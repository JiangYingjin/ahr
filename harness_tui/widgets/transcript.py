from textual.widgets import RichLog
from textual.reactive import reactive
from rich.text import Text
from rich.panel import Panel
from rich.markdown import Markdown


class Transcript(RichLog):
    def __init__(self):
        super().__init__(highlight=True, markup=True, min_width=60)
        self.can_focus = False

    def add_user_message(self, content: str):
        self.write(Panel(content, title="You", border_style="blue"))

    def add_agent_message(self, content: str):
        self.write(Panel(Markdown(content), title="Agent", border_style="green"))

    def add_tool_call(self, tool_name: str, args: dict):
        text = Text(f"  🔧 {tool_name}({args})", style="yellow")
        self.write(text)

    def add_tool_result(self, content: str, success: bool = True):
        style = "green" if success else "red"
        preview = content[:200] + ("..." if len(content) > 200 else "")
        self.write(Text(f"  {'✓' if success else '✗'} {preview}", style=style))

    def add_system_message(self, content: str):
        self.write(Text(f"  ⚙ {content}", style="dim white"))

    def add_error(self, content: str):
        self.write(Panel(content, title="Error", border_style="red"))

    async def stream_token(self, token: str):
        self.write(Text(token, style="green"), width=None)
