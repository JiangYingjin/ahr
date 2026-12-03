"""Context management: sliding/summary windows, tool output truncation."""

from __future__ import annotations

import asyncio
import warnings
from pathlib import Path
from typing import Any

from runtime.core.types import BaseMessage, UserMessage, SystemMessage
from runtime.core.llm import LLMProtocol


# ── Context windows ───────────────────────────────────────


class SlidingWindow:
    def __init__(self, keep_last: int = 30, keep_system: bool = True) -> None:
        self.keep_last: int = keep_last
        self.keep_system: bool = keep_system

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(messages) <= self.keep_last:
            return messages
        if self.keep_system:
            system = [m for m in messages if isinstance(m, SystemMessage)]
            return system + messages[-self.keep_last:]
        return messages[-self.keep_last:]


class DropToolOutputWindow:
    def __init__(self, keep_last_tool_results: int = 5) -> None:
        self.keep_last_tool_results: int = keep_last_tool_results

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        result: list[BaseMessage] = []
        tool_count = 0
        for m in reversed(messages):
            if getattr(m, "type", "") == "tool":
                if tool_count < self.keep_last_tool_results:
                    result.append(m)
                    tool_count += 1
                else:
                    if hasattr(m, "content"):
                        m.content = "[tool output truncated]"
                    result.append(m)
            else:
                result.append(m)
        result.reverse()
        return result


class SummarizeWindow:
    def __init__(self, llm: LLMProtocol, summarize_after: int = 20) -> None:
        self.llm: LLMProtocol = llm
        self.summarize_after: int = summarize_after
        self._cached_summary: str | None = None
        self._pending_summary: asyncio.Task[Any] | None = None

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(messages) <= self.summarize_after:
            return messages
        summary = self._cached_summary or "[Context summarized]"
        return [messages[0], UserMessage(content=f"[Context summary]\n{summary}")] + messages[-(self.summarize_after - 2):]

    def schedule(self, messages: list[BaseMessage]) -> None:
        if len(messages) <= self.summarize_after:
            return
        to_summarize = messages[1:-(self.summarize_after - 2)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                self._pending_summary = asyncio.create_task(self._summarize_async(to_summarize))
            except RuntimeError:
                pass

    async def _summarize_async(self, messages: list[BaseMessage]) -> None:
        conversation = [f"[{m.type}]: {m.content[:500] if isinstance(m.content, str) else str(m.content)[:500]}" for m in messages]
        prompt = ("You are a context compression engine. Summarize the following conversation turns "
                  "for an AI agent that will continue from this point.\n\n"
                  "Requirements:\n"
                  "- Preserve ALL key facts, decisions, tool results, and user requirements\n"
                  "- Keep tool call parameters and their outputs that are still relevant\n"
                  "- Note any pending tasks or incomplete steps\n"
                  "- Output concise but complete — aim for 200-400 words\n\n"
                  f"Conversation to summarize ({len(messages)} turns):\n" + "\n".join(conversation))
        try:
            full: str = ""
            async for chunk in self.llm.astream([UserMessage(content=prompt)]):
                full += chunk.content or ""
            self._cached_summary = full[:2000]
        except Exception as e:
            self._cached_summary = f"[Summary failed: {e}]"


# ── Context Manager ───────────────────────────────────────


class ContextManager:
    def __init__(self, max_tokens: int = 128_000, strategy: str = "sliding_window",
                 keep_last: int = 30, llm: LLMProtocol | None = None) -> None:
        self.max_tokens: int = max_tokens
        self.strategy: str = strategy
        self._sliding: SlidingWindow = SlidingWindow(keep_last=keep_last)
        self._summarize: SummarizeWindow | None = SummarizeWindow(llm=llm) if llm else None
        self._drop_tool: DropToolOutputWindow = DropToolOutputWindow()

    def schedule_summarize(self, messages: list[BaseMessage]) -> None:
        if self._summarize and self.strategy == "summarize_old":
            self._summarize.schedule(messages)

    def trim_messages(self, messages: list[BaseMessage], strategy: str | None = None) -> list[BaseMessage]:
        strat = strategy or self.strategy
        if strat == "sliding_window":
            return self._sliding.apply(messages)
        elif strat == "summarize_old":
            return self._summarize.apply(messages) if self._summarize else self._sliding.apply(messages)
        elif strat == "drop_tool_output":
            return self._drop_tool.apply(messages)
        return messages


# ── System Prompt 组装 ──────────────────────────────────


def build_system_prompt(
    agents_md: Path,
    skills_dir: Path,
    default: str = "You are a helpful AI agent with access to tools.",
    experience: str = "",
    memory: str = "",
    evolved: str = "",
) -> str:
    from runtime.skills import discover_skills, format_available_skills

    parts: list[str] = []
    if agents_md.exists():
        try:
            content = agents_md.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            pass
        else:
            parts.append(f"Instructions from: {agents_md}\n{content}")
    skills = discover_skills(skills_dir)
    if skills:
        parts.append(
            "Skills provide specialized instructions for specific tasks. "
            "Use the load_skill tool to load a skill when a task matches its description."
        )
        parts.append(format_available_skills(skills))
    if memory.strip():
        parts.append(
            "Durable memory from earlier sessions (L0/L1; full entries by name):\n"
            f"<memory>\n{memory.strip()}\n</memory>"
        )
    if experience.strip():
        parts.append(
            "Lessons adopted from previous runs in this domain:\n"
            f"<experience>\n{experience.strip()}\n</experience>"
        )
    if evolved.strip():
        parts.append(
            "Active harness changes adopted from earlier probes "
            "(these override your default behavior):\n"
            f"<evolved_harness>\n{evolved.strip()}\n</evolved_harness>"
        )
    if not parts:
        parts.append(default)
    return "\n\n".join(parts)


__all__ = [
    "ContextManager",
    "build_system_prompt",
]
