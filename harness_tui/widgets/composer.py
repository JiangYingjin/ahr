from textual.widgets import Input
from textual.message import Message


class Composer(Input):
    class Submitted(Message):
        def __init__(self, text: str):
            super().__init__()
            self.text = text

    def __init__(self):
        super().__init__(
            placeholder="Type a message... (/: commands, @: tools, Ctrl+Enter: send)",
        )

    def action_submit(self):
        text = self.value.strip()
        if text:
            self.post_message(self.Submitted(text))
            self.clear()
