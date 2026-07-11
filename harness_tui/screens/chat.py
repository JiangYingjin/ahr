import asyncio
import time
from textual.screen import Screen
from textual.widgets import Static, Input
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.binding import Binding
from textual.message import Message
from rich.text import Text
from rich.panel import Panel
from rich.markdown import Markdown
from harness_tui.modes import AgentMode


class MessageLog(VerticalScroll):
    """对话消息列表，支持最后一条消息实时更新。"""

    def __init__(self):
        super().__init__()
        self.id = "message-log"
        self.can_focus = False
        self._reasoning_buffer = ""

    def _is_at_bottom(self) -> bool:
        try:
            return self.scroll_y >= self.max_scroll_y - 1
        except Exception:
            return True

    def add_user_message(self, content: str):
        self._clear_reasoning()
        self.mount(Static(Panel(content, title="You", border_style="blue")))

    def add_agent_message(self, content: str):
        self._clear_reasoning()
        self.mount(Static(Panel(Markdown(content), title="Agent", border_style="green")))

    def start_agent_stream(self, initial: str = ""):
        self._reasoning_buffer = ""
        if hasattr(self, "_stream_widget") and self._stream_widget:
            # Reuse existing panel (created by add_reasoning), just update content
            self._stream_widget.update(Panel(Markdown(initial or "…"), title="Agent (streaming)", border_style="green"))
        else:
            w = Static(Panel(Markdown(initial or "…"), title="Agent (streaming)", border_style="green"))
            self.mount(w)
            self._stream_widget = w
        if self._is_at_bottom():
            self.scroll_end(animate=False)

    def _clear_reasoning(self):
        self._reasoning_buffer = ""

    def add_reasoning(self, token: str):
        """Show reasoning as dim text inside the streaming agent panel."""
        self._reasoning_buffer += token
        preview = self._reasoning_buffer[-200:]
        if hasattr(self, "_stream_widget") and self._stream_widget:
            self._stream_widget.update(Panel(
                Text(f"[dim]{preview}[/]", style="dim white"),
                title="Agent (thinking)", border_style="green"
            ))
        else:
            # First reasoning token: create the streaming panel preemptively
            w = Static(Panel(
                Text(f"[dim]{preview}[/]", style="dim white"),
                title="Agent (thinking)", border_style="green"
            ))
            self.mount(w)
            self._stream_widget = w

    def update_agent_stream(self, text: str):
        if hasattr(self, "_stream_widget") and self._stream_widget:
            w = self._stream_widget
            w._agent_stream_text = text
            w.update(Panel(Markdown(text), title="Agent (streaming)", border_style="green"))
            if self._is_at_bottom():
                self.scroll_end(animate=False)

    def finalize_agent_stream(self):
        if hasattr(self, "_stream_widget") and self._stream_widget:
            w = self._stream_widget
            text = getattr(w, "_agent_stream_text", "")
            w.update(Panel(Markdown(text) if text else "…", title="Agent", border_style="green"))

    def add_tool_call(self, tool_name: str, args: dict = None, indent: bool = False):
        import json
        prefix = "    ⤷ " if indent else "  🔧 "
        args_str = json.dumps(args, ensure_ascii=False) if args else "{}"
        if len(args_str) > 300:
            args_str = args_str[:300] + "..."
        self.mount(Static(Text(f"{prefix}{tool_name}({args_str})", style="yellow" if not indent else "cyan")))

    def add_tool_result(self, content: str, success: bool = True, indent: bool = False):
        style = "green" if success else "red"
        prefix = "      " if indent else "  "
        self.mount(Static(Text(f"{prefix}{'✓' if success else '✗'} {content[:2000]}", style=style)))

    def add_system_message(self, content: str):
        self.mount(Static(Text(f"  ⚙ {content}", style="dim white")))

    def add_error(self, content: str):
        self.mount(Static(Panel(content, title="Error", border_style="red")))

    def clear_all(self):
        self.remove_children()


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

    def update_status(self, mode: AgentMode = AgentMode.AGENT, tokens: int = 0, steps: int = 0, elapsed: float = 0.0,
                       input_tokens: int = 0, output_tokens: int = 0, cost: float = 0.0,
                       cache_read: int = 0, reasoning: int = 0):
        lbl = mode.label()
        color = mode.color()
        parts = [
            f"[{color}]●[/] [bold {color}]{lbl}[/]",
        ]
        if steps > 0:
            parts.append(f"[dim]steps: {steps}[/]")
        if tokens > 0:
            parts.append(f"[dim]∑{tokens}[/]")
        if input_tokens > 0:
            parts.append(f"[dim]in: {input_tokens}[/]")
        if output_tokens > 0:
            parts.append(f"[dim]out: {output_tokens}[/]")
        if reasoning > 0:
            parts.append(f"[dim]🧠{reasoning}[/]")
        if cache_read > 0:
            pct = round(cache_read / (input_tokens + cache_read) * 100) if (input_tokens + cache_read) > 0 else 0
            parts.append(f"[dim]📦{cache_read}({pct}%)[/]")
        if cost > 0:
            if cost < 0.001:
                parts.append(f"[dim]$~{cost:.6f}[/]")
            else:
                parts.append(f"[dim]$~{cost:.4f}[/]")
        if elapsed > 0:
            parts.append(f"[dim]⏱ {elapsed:.1f}s[/]")
        self.update("  |  ".join(parts))


class StreamingOutput(Static):
    """Accumulates streaming text; MessageLog handles the actual display."""

    def __init__(self):
        super().__init__("")
        self.id = "streaming-output"
        self.display = False
        self._full_text = ""

    def show_stream(self, text: str, message_log: MessageLog):
        self._full_text = text
        message_log.update_agent_stream(text)

    def start_stream(self, message_log: MessageLog):
        self._full_text = ""
        message_log.start_agent_stream()

    def finalize(self, message_log: MessageLog):
        message_log.finalize_agent_stream()

    def clear_stream(self):
        self._full_text = ""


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
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        self.cache_read = 0
        self.reasoning = 0
        self.step_count = 0
        self.session_start = time.time()
        self.tool_trace = []

    def compose(self):
        yield TopBar()
        with Horizontal(id="main-area"):
            with Vertical():
                yield MessageLog()
            yield SidePanel()
        yield Composer()
        yield BottomBar()

    def on_mount(self):
        self.top_bar = self.query_one(TopBar)
        self.message_log = self.query_one(MessageLog)
        self.side_panel = self.query_one(SidePanel)
        self.composer = self.query_one(Composer)
        self.bottom_bar = self.query_one(BottomBar)
        self._refresh_ui()
        self.message_log.add_system_message("Welcome to Agent Harness Runtime. Type a task to begin.")
        self.composer.focus()
        self.streaming = StreamingOutput()
        asyncio.create_task(self._preload_runtime())

    async def _preload_runtime(self):
        self.message_log.add_system_message("Connecting to LLM...")
        await self._ensure_runtime()
        if not self.composer.disabled:
            self.message_log.clear_all()
            self.message_log.add_system_message("Welcome to Agent Harness Runtime. Type a task to begin.")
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
        if cmd == "/new":
            self.action_new_session()
        elif cmd == "/mode":
            self._cycle_mode()
        elif cmd == "/clear":
            self.message_log.clear_all()
        elif cmd == "/plan":
            self.mode = AgentMode.PLAN
            self._refresh_ui()
            self.message_log.add_system_message("Switched to Plan mode")
        elif cmd == "/agent":
            self.mode = AgentMode.AGENT
            self._refresh_ui()
            self.message_log.add_system_message("Switched to Agent mode")
        elif cmd == "/yolo":
            self.mode = AgentMode.YOLO
            self._refresh_ui()
            self.message_log.add_system_message("⚠ Switched to YOLO mode")
        elif cmd == "/help":
            self.message_log.add_system_message(
                "Commands: /new, /mode, /plan, /agent, /yolo, /clear, /help"
            )
        else:
            self.message_log.add_system_message(f"Unknown: {cmd}")

    def action_cycle_mode(self):
        self._cycle_mode()

    def _cycle_mode(self):
        self.mode = self.mode.next()
        self._refresh_ui()
        self.message_log.add_system_message(f"Mode → {self.mode.label()}")

    def action_new_session(self):
        self.message_log.clear_all()
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        self.cache_read = 0
        self.reasoning = 0
        self.step_count = 0
        self.tool_trace = []
        self.session_start = time.time()
        self._refresh_ui()
        self.message_log.add_system_message("New session started")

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
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost=self.cost,
            cache_read=self.cache_read,
            reasoning=self.reasoning,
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

    def _estimate_cost(self, usage: dict) -> float:
        return usage.get("cost", 0.0)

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
            self.message_log.add_system_message("Waiting for LLM connection...")
        asyncio.create_task(self._run_agent_async(task))

    async def _run_agent_async(self, task: str):
        await self._ensure_runtime()
        self.message_log.add_user_message(task)
        self.composer.disabled = True
        await self._execute(task)

    async def _execute(self, task: str):
        try:
            seen_tool_results = 0
            self.tool_trace = []
            stream_started = False
            async for event_type, data in self.runtime.astream_tokens(task, recursion_limit=30):
                if event_type == "token":
                    token, full = data
                    self.message_log._clear_reasoning()
                    if not stream_started:
                        self.streaming.start_stream(self.message_log)
                        stream_started = True
                    self.streaming.show_stream(full, self.message_log)

                elif event_type == "reasoning":
                    self.message_log.add_reasoning(data)

                elif event_type == "tool_start":
                    tool_name, tool_args = data
                    self.message_log._clear_reasoning()
                    if stream_started:
                        self.streaming.finalize(self.message_log)
                    self.message_log.add_tool_call(tool_name, tool_args)
                    self.tool_trace.append(tool_name)

                elif event_type == "tool_result":
                    tool_name, content = data
                    self.message_log.add_tool_result(content)

                elif event_type == "sub_tool_call":
                    tool_name, tool_args = data
                    self.message_log.add_tool_call(tool_name, tool_args, indent=True)

                elif event_type == "sub_tool_result":
                    tool_name, content = data
                    self.message_log.add_tool_result(content, indent=True)

                elif event_type == "sub_done":
                    result = data
                    self.message_log.add_system_message(
                        f"Sub-agent done: {result.step_count} steps, {result.total_tokens} tokens, ${result.cost:.6f}"
                    )

                elif event_type == "sub_error":
                    self.message_log.add_error(f"Sub-agent error: {data}")

                elif event_type == "agent_done":
                    text, state = data
                    if text.strip() and not stream_started:
                        self.message_log.add_agent_message(text)
                    elif text.strip():
                        self.message_log.finalize_agent_stream()
                    self.total_tokens = state.get("total_tokens", 0) or self.total_tokens
                    self.step_count = state.get("step_count", 0) or self.step_count
                    usage = state.get("_usage", {})
                    if usage:
                        self.input_tokens = usage.get("input_tokens", 0) or self.input_tokens
                        self.output_tokens = usage.get("output_tokens", 0) or self.output_tokens
                        self.cost = self._estimate_cost(usage)
                        self.cache_read = usage.get("cache_read_tokens", 0) or self.cache_read
                        self.reasoning = usage.get("reasoning_tokens", 0) or self.reasoning

                elif event_type == "error":
                    self.message_log.add_error(str(data))

                elif event_type == "done":
                    pass  # streaming stays visible until next input

                self._refresh_ui()

            if not self.tool_trace and self.step_count == 0:
                self.message_log.add_agent_message("Task completed.")
        except Exception as e:
            self.message_log.add_error(str(e))
        finally:
            self.composer.disabled = False
            self.composer.focus()
