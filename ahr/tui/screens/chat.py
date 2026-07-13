"""聊天屏幕 — 受 KiloCode 启发的 Agent Harness Runtime 终端界面。"""

import asyncio
import time
from textual.screen import Screen
from textual.widgets import Static, Input, TextArea
from textual.containers import Horizontal, Vertical, VerticalScroll, Container
from textual.binding import Binding
from textual.message import Message
from rich.text import Text
from rich.panel import Panel
from rich.markdown import Markdown
from ahr.tui.modes import AgentMode


# ── 主题色（受 KiloCode 启发）─────────────────────────────────
HIGHLIGHT = "#38bdf8"
WARNING = "#f59e0b"
SUCCESS = "#22c55e"
ERROR = "#ef4444"
MUTED = "#64748b"
TEXT = "#f8fafc"
SURFACE = "#0f172a"


class MessageLog(VerticalScroll):
    """对话消息列表，KiloCode 风格：用户/助手/工具/推理各有独立样式。"""

    def __init__(self):
        super().__init__()
        self.id = "message-log"
        self.can_focus = False
        self._stream_buf = ""
        self._stream_dirty = False
        self._stream_timer = self.set_interval(1 / 30, self._flush_stream)
        self._reasoning_buf = ""

    def _is_at_bottom(self) -> bool:
        """检查滚动是否在底部。"""
        try:
            return self.scroll_y >= self.max_scroll_y - 1
        except Exception:
            return True

    def _flush_stream(self):
        """将流缓冲区刷入显示的 Panel 控件。"""
        if self._stream_dirty and hasattr(self, "_stream_widget"):
            w = self._stream_widget
            w.update(Panel(Text(self._stream_buf, style=TEXT), title="Agent", border_style="none"))
            self._stream_dirty = False
            if self._is_at_bottom():
                self.scroll_end(animate=False)

    def add_user_message(self, content: str):
        """添加用户消息到消息列表。"""
        ta = TextArea(content, read_only=True, show_line_numbers=False, language=None)
        ta.can_focus = True
        self.mount(ta)

    def add_agent_message(self, content: str):
        """添加完整的 Agent 消息（非流式）。"""
        w = Static(Panel(Markdown(content), title="", border_style="none"))
        self.mount(w)

    def start_agent_stream(self, initial: str = ""):
        """开始流式输出 Agent 消息。"""
        self._stream_buf = initial
        w = Static(Panel(Text(initial or "", style=TEXT), title="Agent", border_style="none"))
        self.mount(w)
        self._stream_widget = w
        if self._is_at_bottom():
            self.scroll_end(animate=False)

    def update_agent_stream(self, text: str):
        """更新流式输出的文本内容。"""
        self._stream_buf = text
        self._stream_dirty = True

    def finalize_agent_stream(self):
        """完成流式输出，刷入最终内容。"""
        self._flush_stream()
        self._stream_dirty = False
        self._stream_buf = ""
        if hasattr(self, "_stream_widget"):
            del self._stream_widget

    def _reasoning_widget_refresh(self):
        """创建或刷新推理过程显示控件。"""
        if not hasattr(self, "_reasoning_widget"):
            w = Static(Panel(Text("", style=MUTED), title="reasoning", border_style="dim"))
            self.mount(w)
            self._reasoning_widget = w
        self._reasoning_widget.update(
            Panel(Text(self._reasoning_buf, style=MUTED), title="reasoning", border_style="dim")
        )
        if self._is_at_bottom():
            self.scroll_end(animate=False)

    def add_reasoning(self, token: str):
        """添加推理过程的文本片段。"""
        self._reasoning_buf += token
        self._reasoning_widget_refresh()

    def finalize_reasoning(self):
        """完成推理显示，移除推理控件。"""
        self._reasoning_buf = ""
        if hasattr(self, "_reasoning_widget"):
            del self._reasoning_widget

    def add_tool_call(self, tool_name: str, args: dict = None, indent: bool = False):
        """在消息列表中显示工具调用。"""
        import json
        prefix = "    ⤷ " if indent else "  🔧 "
        args_str = json.dumps(args, ensure_ascii=False)[:300] if args else "{}"
        self.mount(Static(Text(f"{prefix}{tool_name}({args_str})", style=MUTED if indent else WARNING)))

    def add_tool_result(self, content: str, success: bool = True, indent: bool = False):
        """在消息列表中显示工具执行结果。"""
        style = SUCCESS if success else ERROR
        prefix = "      " if indent else "  "
        self.mount(Static(Text(f"{prefix}{'✓' if success else '✗'} {content[:2000]}", style=style)))

    def add_system_message(self, content: str):
        """在消息列表中显示系统消息。"""
        self.mount(Static(Text(f"  ⚙ {content}", style=MUTED)))

    def add_error(self, content: str):
        """在消息列表中显示错误消息。"""
        self.mount(Static(Panel(content, title="Error", border_style="red")))

    def clear_all(self):
        """清空所有消息。"""
        self.remove_children()


class AgentComposer(Container):
    """输入区：Input（Enter 发送）+ 快捷键提示。"""

    def __init__(self):
        super().__init__()
        self.id = "composer"
        self._input = Input(placeholder="Type a message...", id="input-area")
        self._hint = Static("", id="composer-hint")

    def compose(self):
        yield self._input
        yield self._hint

    def on_mount(self):
        self.focus()
        self._update_hint()

    def _update_hint(self):
        self._hint.update(Text("  ⌃N new  |  ⌃L sidebar  |  Tab mode  |  /help", style=MUTED))

    @property
    def text(self):
        return self._input.value

    @text.setter
    def text(self, value):
        self._input.value = value

    @property
    def disabled(self):
        return self._input.disabled

    @disabled.setter
    def disabled(self, value):
        self._input.disabled = value

    def focus(self):
        self._input.focus()

    def clear(self):
        self._input.clear()


class TopBar(Static):
    """顶部栏：显示模式、模型名和上下文百分比。"""

    def __init__(self):
        super().__init__("")
        self.id = "top-bar"

    def update_status(self, mode: AgentMode = AgentMode.AGENT, model: str = "—", ctx_pct: int = 0, phase: str = "idle"):
        """更新顶部栏显示的状态信息。"""
        lbl = mode.label()
        color = mode.color()
        phase_text = ""
        if phase == "sending":
            phase_text = " [dim]sending[/]"
        elif phase == "waiting":
            phase_text = " [dim]waiting for assistant[/]"
        self.update(
            f"[bold]⚡ Agent Harness[/]  "
            f"[bold {color}][{lbl}][/]{phase_text}  "
            f"[dim]{model}[/]  "
            f"[dim]{ctx_pct}% ctx[/]"
        )


class StatusBar(Static):
    """KiloCode 风格底部状态栏：左侧模式+耗时，右侧 steps+tokens+cost。"""

    def __init__(self):
        super().__init__("")
        self.id = "status-bar"

    def update_status(self, mode: AgentMode = AgentMode.AGENT, tokens: int = 0, steps: int = 0, elapsed: float = 0.0,
                       input_tokens: int = 0, output_tokens: int = 0, cost: float = 0.0,
                        cache_read: int = 0, subagent_count: int = 0, phase: str = "idle"):
        """更新底部状态栏显示的所有状态信息。"""
        lbl = mode.label()
        color = mode.color()

        # 左侧：模式符号+耗时
        if phase == "running":
            left = f"[{color}]●[/] [dim]{elapsed:.1f}s[/]"
        else:
            left = f"[{color}]▣[/] [dim]{elapsed:.1f}s[/]"

        if subagent_count > 0:
            left += f" [dim]· {subagent_count} agent{'s' if subagent_count > 1 else ''}[/]"

        if steps > 0:
            left += f" [dim]· {steps:,} steps[/]"

        # 右侧：用量信息
        right_parts = []
        if tokens > 0:
            right_parts.append(f"[dim]{tokens:,} tok[/]")
        if input_tokens > 0:
            right_parts.append(f"[dim]in: {input_tokens:,}[/]")
        if output_tokens > 0:
            right_parts.append(f"[dim]out: {output_tokens:,}[/]")
        if cache_read > 0:
            right_parts.append(f"[dim]cache: {cache_read:,}[/]")
        if cost > 0:
            if cost < 0.001:
                right_parts.append(f"[dim]$~{cost:.6f}[/]")
            else:
                right_parts.append(f"[dim]$~{cost:.4f}[/]")
        right = "  ".join(right_parts) if right_parts else ""

        if right:
            self.update(f"  {left}{' ' * max(1, 20 - len(left))}{right}")
        else:
            self.update(f"  {left}")


class SidePanel(Static):
    """侧边栏：显示会话摘要和工具调用记录。"""

    def __init__(self):
        super().__init__("")
        self.id = "sidebar"

    def update_trace(self, step_count: int = 0, token_count: int = 0, tool_calls: list = None):
        """更新侧边栏的跟踪信息。"""
        lines = ["[bold]📋 Session[/]"]
        lines.append(f"  Steps: {step_count:,}")
        lines.append(f"  Tokens: {token_count:,}")
        lines.append("")
        lines.append("[bold]🔧 Tools[/]")
        if tool_calls:
            for tc in (tool_calls or [])[-8:]:
                lines.append(f"  ├─ {tc}")
        else:
            lines.append("  [dim](run a task)[/]")
        self.update("\n".join(lines))


class ChatScreen(Screen):
    """主聊天屏幕：管理输入、消息流和运行时交互。"""

    BINDINGS = [
        Binding("tab", "cycle_mode", "Mode"),
        Binding("escape", "focus_input", "Focus"),
        Binding("ctrl+l", "app.action_toggle_sidebar", "Sidebar"),
        Binding("ctrl+n", "new_session", "New"),
    ]

    def __init__(self, runtime=None):
        super().__init__()
        self._runtime = runtime
        self._runtime_lock = asyncio.Lock()
        self._runtime_ready = runtime is not None
        self.mode = AgentMode.AGENT
        self.phase = "idle"  # idle / sending / waiting
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        self.cache_read = 0
        self.reasoning = 0
        self.step_count = 0
        self.session_start = time.time()
        self.tool_trace = []
        self.subagent_count = 0

    def compose(self):
        yield TopBar()
        with Horizontal(id="main-area"):
            with Vertical():
                yield MessageLog()
            yield SidePanel()
        yield AgentComposer()
        yield StatusBar()

    def on_mount(self):
        """应用挂载：初始化各控件引用并预加载运行时。"""
        self.top_bar = self.query_one(TopBar)
        self.message_log = self.query_one(MessageLog)
        self.side_panel = self.query_one(SidePanel)
        self.composer = self.query_one(AgentComposer)
        self.status_bar = self.query_one(StatusBar)
        self._refresh_ui()
        self.message_log.add_system_message("Agent Harness Runtime ready.")
        self.composer.focus()
        asyncio.create_task(self._preload_runtime())

    async def _preload_runtime(self):
        """后台预加载 LLM 运行时。"""
        self.message_log.add_system_message("Connecting to LLM...")
        await self._ensure_runtime()
        if not self.composer.disabled:
            self.message_log.clear_all()
            self.message_log.add_system_message("Agent Harness Runtime ready.")
            self.top_bar.update_status(mode=self.mode, model="—", ctx_pct=0)

    # ── 事件处理 ────────────────────────────────────────────────────────

    def on_input_submitted(self, event: Input.Submitted):
        """处理输入框的 Enter 提交事件。"""
        text = event.value.strip()
        if not text:
            return
        self.composer.clear()
        if text.startswith("/"):
            self._handle_slash(text)
        else:
            self._run_agent(text)

    def on_text_area_changed(self, event):
        """处理 TextArea 变化事件 — 预留未来功能（@ 自动补全、历史记录）。"""
        pass

    def _handle_slash(self, text: str):
        """处理斜杠命令（如 /new、/mode、/clear 等）。"""
        parts = text.split(maxsplit=1)
        cmd = parts[0].lower()
        if cmd == "/new":
            self.action_new_session()
        elif cmd == "/mode":
            self._cycle_mode()
        elif cmd == "/clear":
            self.message_log.clear_all()
        elif cmd == "/plan":
            self.mode = AgentMode.PLAN; self._refresh_ui(); self.message_log.add_system_message("Plan mode")
        elif cmd == "/agent":
            self.mode = AgentMode.AGENT; self._refresh_ui(); self.message_log.add_system_message("Agent mode")
        elif cmd == "/yolo":
            self.mode = AgentMode.YOLO; self._refresh_ui(); self.message_log.add_system_message("⚠ YOLO mode")
        elif cmd == "/help":
            self.message_log.add_system_message("Commands: /new /mode /plan /agent /yolo /clear /help")
        else:
            self.message_log.add_system_message(f"Unknown: {cmd}")

    def action_cycle_mode(self):
        """快捷键操作：循环切换模式。"""
        self._cycle_mode()

    def _cycle_mode(self):
        """循环切换到下一个 Agent 模式。"""
        self.mode = self.mode.next()
        self._refresh_ui()
        self.message_log.add_system_message(f"Mode → {self.mode.label()}")

    def action_new_session(self):
        """快捷键操作：重置会话状态。"""
        self.message_log.clear_all()
        self.total_tokens = 0; self.input_tokens = 0; self.output_tokens = 0
        self.cost = 0.0; self.cache_read = 0
        self.step_count = 0; self.tool_trace = []; self.subagent_count = 0
        self.session_start = time.time(); self.phase = "idle"
        self._refresh_ui()
        self.message_log.add_system_message("Session cleared.")

    def toggle_sidebar(self):
        """切换侧边栏的显示/隐藏。"""
        sp = self.query_one("#sidebar")
        sp.display = not sp.display

    def action_focus_input(self):
        """快捷键操作：聚焦到输入框。"""
        self.composer.focus()

    def _refresh_ui(self):
        """刷新所有 UI 组件的状态显示。"""
        self.top_bar.update_status(mode=self.mode, ctx_pct=self._calc_context_pct(), phase=self.phase)
        self.status_bar.update_status(
            mode=self.mode, tokens=self.total_tokens, steps=self.step_count,
            elapsed=time.time() - self.session_start,
            input_tokens=self.input_tokens, output_tokens=self.output_tokens,
            cost=self.cost, cache_read=self.cache_read,
            subagent_count=self.subagent_count, phase=self.phase,
        )
        self.side_panel.update_trace(
            step_count=self.step_count, token_count=self.total_tokens, tool_calls=self.tool_trace,
        )

    def _calc_context_pct(self) -> int:
        """计算上下文窗口使用百分比（基于 128K 窗口）。"""
        if self.total_tokens == 0:
            return 0
        return min(100, int(self.total_tokens / 128000 * 100))

    def _estimate_cost(self, usage: dict) -> float:
        """从用量数据估算费用。"""
        cd = usage.get("cost_details", {})
        return cd.get("upstream_inference_cost", 0.0)

    # ── 运行时交互 ─────────────────────────────────────────────────────

    async def _ensure_runtime(self):
        """确保运行时已加载（带双重检查的单次初始化）。"""
        if self._runtime_ready:
            return
        async with self._runtime_lock:
            if self._runtime_ready:
                return
            self.message_log.add_system_message("Loading runtime...")
            from ahr.factory import build_runtime
            self._runtime = await asyncio.to_thread(build_runtime)
            self._runtime_ready = True

    @property
    def runtime(self):
        return self._runtime

    def _run_agent(self, task: str):
        """启动 Agent 运行。"""
        self.phase = "sending"
        self._refresh_ui()
        if self._runtime is None and not self._runtime_ready:
            self.message_log.add_system_message("Waiting for LLM connection...")
        asyncio.create_task(self._run_agent_async(task))

    async def _run_agent_async(self, task: str):
        """异步执行 Agent 任务，处理状态切换和异常。"""
        try:
            await self._ensure_runtime()
            self.phase = "waiting"
            self._refresh_ui()
            self.message_log.add_user_message(task)
            self.composer.disabled = True
            await self._execute(task)
        except Exception as e:
            self.message_log.add_error(f"Task error: {e}")
        finally:
            self.phase = "idle"
            self.composer.disabled = False
            self.composer.focus()
            self._refresh_ui()

    async def _execute(self, task: str):
        """核心执行循环：处理 astream_events 事件流并更新 UI。"""
        thread_id = f"chat_{id(self)}"
        try:
            stream_started = False
            self.tool_trace = []
            self.subagent_count = 0
            self.phase = "running"
            self._refresh_ui()
            async for event_type, data in self.runtime.astream_events(task, recursion_limit=5, thread_id=thread_id):

                if event_type == "token":
                    token, full = data
                    self.message_log.finalize_reasoning()
                    if not stream_started:
                        self.message_log.start_agent_stream()
                        stream_started = True
                    self.message_log.update_agent_stream(full)

                elif event_type == "reasoning":
                    self.message_log.add_reasoning(data)

                elif event_type == "tool_start":
                    tool_name, tool_args = data
                    self.message_log.finalize_reasoning()
                    if stream_started:
                        self.message_log.finalize_agent_stream()
                        stream_started = False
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
                    self.subagent_count += 1
                    self.total_tokens += result.total_tokens
                    self.cost += result.cost
                    self.message_log.add_system_message(
                        f"Sub-agent done: {result.step_count:,} steps, {result.total_tokens:,} tok, ${result.cost:.6f}"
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
                        self.cache_read = usage.get("cache_read_tokens", 0) or self.cache_read
                        self.cost = self._estimate_cost(usage)

                elif event_type == "error":
                    self.message_log.add_error(str(data))

                elif event_type == "done":
                    pass

                self._refresh_ui()
                await asyncio.sleep(0)

            if not self.tool_trace and self.step_count == 0:
                self.message_log.add_agent_message("Task completed.")
        except Exception as e:
            self.message_log.add_error(str(e))
