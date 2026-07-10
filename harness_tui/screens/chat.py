import asyncio
import time
from textual.screen import Screen
from textual.widgets import Static, RichLog, Input
from textual.containers import Horizontal, Vertical
from textual.binding import Binding
from textual.message import Message
from rich.text import Text
from rich.panel import Panel
from rich.markdown import Markdown
from harness_tui.modes import AgentMode


class Transcript(RichLog):
    def __init__(self):
        super().__init__(highlight=True, markup=True, min_width=60)
        self.can_focus = False

    def add_user_message(self, content: str):
        self.write(Panel(content, title="You", border_style="blue"))

    def add_agent_message(self, content: str):
        self.write(Panel(Markdown(content), title="Agent", border_style="green"))

    def add_tool_call(self, tool_name: str, args: dict = None):
        args_str = str(args or {})
        self.write(Text(f"  🔧 {tool_name}({args_str})", style="yellow"))

    def add_tool_result(self, content: str, success: bool = True):
        style = "green" if success else "red"
        self.write(Text(f"  {'✓' if success else '✗'} {content[:500]}", style=style))

    def add_system_message(self, content: str):
        self.write(Text(f"  ⚙ {content}", style="dim white"))

    def add_error(self, content: str):
        self.write(Panel(content, title="Error", border_style="red"))


class Composer(Input):
    class Submitted(Message):
        def __init__(self, text: str):
            super().__init__()
            self.text = text

    def __init__(self):
        super().__init__(placeholder="Type a message... (/:commands, Ctrl+Enter: send)")
        self.id = "composer"

    def action_submit(self):
        text = self.value.strip()
        if text:
            self.post_message(self.Submitted(text))
            self.clear()


class TopBar(Static):
    def __init__(self):
        super().__init__("")
        self.id = "top-bar"

    def update_status(self, mode: AgentMode = AgentMode.AGENT, model: str = "—", ctx_pct: int = 0):
        lbl = mode.label()
        color = mode.color()
        self.update(
            f"[bold]⚡ Agent Harness[/]  "
            f"[bold {color}][{lbl}][/]  "
            f"[dim]{model}[/]  "
            f"[dim]{ctx_pct}% ctx[/]"
        )


class BottomBar(Static):
    def __init__(self):
        super().__init__("")
        self.id = "bottom-bar"

    def update_status(self, mode: AgentMode = AgentMode.AGENT, tokens: int = 0, steps: int = 0, elapsed: float = 0.0):
        lbl = mode.label()
        color = mode.color()
        parts = [
            f"[{color}]●[/] [bold {color}]{lbl}[/]",
            f"[dim]steps: {steps}[/]",
            f"[dim]tokens: {tokens}[/]",
        ]
        if elapsed > 0:
            parts.append(f"[dim]⏱ {elapsed:.1f}s[/]")
        self.update("  |  ".join(parts))


class StreamingOutput(Static):
    """Displays streaming token text in real-time, styled like an agent message."""

    def __init__(self):
        super().__init__("")
        self.id = "streaming-output"
        self.display = False
        self._full_text = ""

    def show_stream(self, text: str):
        self._full_text = text
        self.display = True
        self.update(f"[bold green]Agent (streaming)[/]\n{text}")

    def finalize(self):
        if self._full_text:
            self.update(f"[bold green]Agent[/]\n{self._full_text}")

    def show_final(self, text: str):
        self._full_text = text
        self.display = True
        self.update(f"[bold green]Agent[/]\n{text}")

    def clear_stream(self):
        self._full_text = ""
        self.display = False
        self.update("")


class SidePanel(Static):
    def __init__(self):
        super().__init__("")
        self.id = "sidebar"

    def update_trace(self, step_count: int = 0, token_count: int = 0, tool_calls: list = None):
        lines = []
        lines.append("[bold]📋 Session[/]")
        lines.append(f"  Steps: {step_count}")
        lines.append(f"  Tokens: {token_count}")
        lines.append("")
        lines.append("[bold]🔧 Tool Trace[/]")
        if tool_calls:
            for tc in (tool_calls or [])[-5:]:
                lines.append(f"  ├─ {tc}")
        else:
            lines.append("  [dim](run a task to see trace)[/]")
        self.update("\n".join(lines))


class ChatScreen(Screen):
    BINDINGS = [
        Binding("tab", "cycle_mode", "Cycle Mode"),
        Binding("escape", "focus_input", "Focus Input"),
        Binding("ctrl+l", "app.action_toggle_sidebar", "Sidebar"),
    ]

    def __init__(self, runtime=None):
        super().__init__()
        self._runtime = runtime
        self._runtime_lock = asyncio.Lock()
        self._runtime_ready = runtime is not None
        self.mode = AgentMode.AGENT
        self.total_tokens = 0
        self.step_count = 0
        self.session_start = time.time()
        self.tool_trace = []

    def compose(self):
        yield TopBar()
        with Horizontal(id="main-area"):
            with Vertical():
                yield Transcript()
                yield StreamingOutput()
            yield SidePanel()
        yield Composer()
        yield BottomBar()

    def on_mount(self):
        self.top_bar = self.query_one(TopBar)
        self.transcript = self.query_one(Transcript)
        self.streaming = self.query_one(StreamingOutput)
        self.side_panel = self.query_one(SidePanel)
        self.composer = self.query_one(Composer)
        self.bottom_bar = self.query_one(BottomBar)
        self._refresh_ui()
        self.transcript.add_system_message("Welcome to Agent Harness Runtime. Type a task to begin.")
        self.composer.focus()
        # 后台预加载 runtime：用户阅读欢迎消息 + 打字期间完成 1.5s 构建
        asyncio.create_task(self._preload_runtime())

    async def _preload_runtime(self):
        self.streaming.display = True
        self.streaming.update("[dim]⏳ Connecting to LLM...[/]")
        await self._ensure_runtime()
        # 如果用户尚未提交任务（composer 未被禁用），清理 loading 提示
        if not self.composer.disabled:
            self.streaming.clear_stream()
            self.top_bar.update_status(mode=self.mode, model="—", ctx_pct=0)


    def on_composer_submitted(self, message: Composer.Submitted):
        text = message.text
        if text.startswith("/"):
            self._handle_slash(text)
        else:
            self._run_agent(text)

    def _handle_slash(self, text: str):
        parts = text.split(maxsplit=1)
        cmd = parts[0].lower()
        if cmd == "/mode":
            self._cycle_mode()
        elif cmd == "/clear":
            self.transcript.clear()
        elif cmd == "/plan":
            self.mode = AgentMode.PLAN
            self._refresh_ui()
            self.transcript.add_system_message("Switched to Plan mode")
        elif cmd == "/agent":
            self.mode = AgentMode.AGENT
            self._refresh_ui()
            self.transcript.add_system_message("Switched to Agent mode")
        elif cmd == "/yolo":
            self.mode = AgentMode.YOLO
            self._refresh_ui()
            self.transcript.add_system_message("⚠ Switched to YOLO mode")
        elif cmd == "/help":
            self.transcript.add_system_message(
                "Commands: /mode, /plan, /agent, /yolo, /clear, /help"
            )
        else:
            self.transcript.add_system_message(f"Unknown: {cmd}")

    def action_cycle_mode(self):
        self._cycle_mode()

    def _cycle_mode(self):
        self.mode = self.mode.next()
        self._refresh_ui()
        self.transcript.add_system_message(f"Mode → {self.mode.label()}")

    def action_new_session(self):
        self.transcript.clear()
        self.total_tokens = 0
        self.step_count = 0
        self.tool_trace = []
        self.session_start = time.time()
        self._refresh_ui()
        self.transcript.add_system_message("New session started")

    def toggle_sidebar(self):
        sp = self.query_one("#sidebar")
        sp.display = not sp.display

    def action_focus_input(self):
        self.composer.focus()

    def _refresh_ui(self):
        self.top_bar.update_status(
            mode=self.mode,
            ctx_pct=self._calc_context_pct(),
        )
        self.bottom_bar.update_status(
            mode=self.mode,
            tokens=self.total_tokens,
            steps=self.step_count,
            elapsed=time.time() - self.session_start,
        )
        self.side_panel.update_trace(
            step_count=self.step_count,
            token_count=self.total_tokens,
            tool_calls=self.tool_trace,
        )

    def _calc_context_pct(self) -> int:
        if self.total_tokens == 0:
            return 0
        return min(100, int(self.total_tokens / 128000 * 100))

    async def _ensure_runtime(self):
        if self._runtime_ready:
            return
        async with self._runtime_lock:
            if self._runtime_ready:
                return
            self.streaming.display = True
            self.streaming.update("[dim]⏳ Loading runtime... (first task only)[/]")
            from harness_tui.cli import build_runtime
            self._runtime = await asyncio.to_thread(build_runtime)
            self._runtime_ready = True
            self.streaming.clear_stream()

    @property
    def runtime(self):
        return self._runtime

    def _run_agent(self, task: str):
        if self._runtime is None and not self._runtime_ready:
            self.streaming.show_stream("Connecting to LLM...")
        asyncio.create_task(self._run_agent_async(task))

    async def _run_agent_async(self, task: str):
        await self._ensure_runtime()
        self.streaming.clear_stream()
        self.transcript.add_user_message(task)
        self.composer.disabled = True
        await self._execute(task)

    async def _execute(self, task: str):
        try:
            seen_tool_results = 0
            self.tool_trace = []
            async for event_type, data in self.runtime.astream_tokens(task, recursion_limit=30):
                if event_type == "token":
                    token, full = data
                    self.streaming.show_stream(full)

                elif event_type == "tool_start":
                    tool_name, tool_args = data
                    self.streaming.finalize()
                    self.transcript.add_tool_call(tool_name, tool_args)
                    self.tool_trace.append(tool_name)

                elif event_type == "tool_end":
                    tool_name, content = data
                    self.transcript.add_tool_result(content)

                elif event_type == "agent_done":
                    text, state = data
                    if text.strip():
                        self.streaming.show_final(text)
                    else:
                        self.streaming.finalize()
                    self.total_tokens = state.get("total_tokens", 0) or self.total_tokens
                    self.step_count = state.get("step_count", 0) or self.step_count

                elif event_type == "error":
                    self.transcript.add_error(str(data))
                    self.streaming.hide()

                elif event_type == "done":
                    pass  # streaming stays visible until next input

                self._refresh_ui()

            if not self.tool_trace and self.step_count == 0:
                self.streaming.show_final("Task completed.")
        except Exception as e:
            self.transcript.add_error(str(e))
        finally:
            self.composer.disabled = False
            self.composer.focus()
