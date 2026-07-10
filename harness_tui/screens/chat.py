import asyncio
import time
from textual.screen import Screen
from textual.layouts.grid import GridLayout
from textual.widgets import Header as TextualHeader
from textual.binding import Binding
from harness_tui.widgets.header import Header
from harness_tui.widgets.transcript import Transcript
from harness_tui.widgets.composer import Composer
from harness_tui.widgets.sidebar import Sidebar
from harness_tui.widgets.status_bar import StatusBar
from harness_tui.modes import AgentMode


class ChatScreen(Screen):
    BINDINGS = [
        Binding("ctrl+n", "new_session", "New Session"),
        Binding("ctrl+s", "toggle_sidebar", "Sidebar"),
        Binding("tab", "cycle_mode", "Cycle Mode"),
        Binding("ctrl+c", "app.quit", "Quit"),
        Binding("escape", "focus_composer", "Focus Input"),
    ]

    def __init__(self, runtime=None):
        super().__init__()
        self.runtime = runtime
        self.mode = AgentMode.AGENT
        self.total_tokens = 0
        self.step_count = 0
        self.session_start = time.time()

    def compose(self):
        yield Header()
        yield Transcript()
        yield Sidebar()
        yield Composer()
        yield StatusBar()

    def on_mount(self):
        self.header = self.query_one(Header)
        self.transcript = self.query_one(Transcript)
        self.sidebar = self.query_one(Sidebar)
        self.composer = self.query_one(Composer)
        self.status_bar = self.query_one(StatusBar)
        self._update_ui()
        self.transcript.add_system_message("Welcome to Agent Harness Runtime. Type a task to begin.")
        self.composer.focus()

    def on_composer_submitted(self, message: Composer.Submitted):
        text = message.text
        if text.startswith("/"):
            self._handle_slash_command(text)
        else:
            self.run_agent_task(text)

    def _handle_slash_command(self, text: str):
        parts = text.split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""
        if cmd == "/mode":
            self._cycle_mode()
        elif cmd == "/clear":
            self.transcript.clear()
        elif cmd == "/plan":
            self.mode = AgentMode.PLAN
            self._update_ui()
            self.transcript.add_system_message("Switched to Plan mode")
        elif cmd == "/agent":
            self.mode = AgentMode.AGENT
            self._update_ui()
            self.transcript.add_system_message("Switched to Agent mode")
        elif cmd == "/yolo":
            self.mode = AgentMode.YOLO
            self._update_ui()
            self.transcript.add_system_message("Switched to YOLO mode")
        elif cmd == "/help":
            self.transcript.add_system_message(
                "Commands: /mode, /plan, /agent, /yolo, /clear, /help"
            )
        else:
            self.transcript.add_system_message(f"Unknown command: {cmd}")

    def action_cycle_mode(self):
        self._cycle_mode()

    def _cycle_mode(self):
        self.mode = self.mode.next()
        self._update_ui()
        self.transcript.add_system_message(f"Switched to {self.mode.label()} mode")

    def action_new_session(self):
        self.transcript.clear()
        self.total_tokens = 0
        self.step_count = 0
        self.session_start = time.time()
        self._update_ui()
        self.transcript.add_system_message("New session started")

    def action_toggle_sidebar(self):
        self.sidebar.display = not self.sidebar.display

    def action_focus_composer(self):
        self.composer.focus()

    def _update_ui(self):
        self.header.mode = self.mode
        self.status_bar.mode = self.mode
        self.status_bar.total_tokens = self.total_tokens
        self.status_bar.step_count = self.step_count
        self.status_bar.elapsed = time.time() - self.session_start

    def run_agent_task(self, task: str):
        if not self.runtime:
            self.transcript.add_error("No AgentRuntime configured. Set up .env and restart.")
            return
        self.transcript.add_user_message(task)
        self.composer.disabled = True
        asyncio.create_task(self._execute_task(task))

    async def _execute_task(self, task: str):
        try:
            result = await self.runtime.ainvoke(task, recursion_limit=30)
            final = result["messages"][-1]
            content = final.content if hasattr(final, "content") else str(final)
            self.transcript.add_agent_message(content[:2000])
            self.total_tokens = result.get("total_tokens", 0)
            self.step_count = result.get("step_count", 0)
            for tr in result.get("tool_results", []):
                self.transcript.add_tool_call(tr["tool"], {})
                self.transcript.add_tool_result(tr["content"][:200])
            self._update_ui()
        except Exception as e:
            self.transcript.add_error(str(e))
        finally:
            self.composer.disabled = False
            self.composer.focus()
