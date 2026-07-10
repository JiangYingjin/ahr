import asyncio
from typing import Any, Optional

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel


class SlidingWindow:
    def __init__(self, keep_last: int = 30, keep_system: bool = True):
        self.keep_last = keep_last
        self.keep_system = keep_system

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(messages) <= self.keep_last:
            return messages
        if self.keep_system:
            system = [m for m in messages if m.type == "system"]
            recent = messages[-self.keep_last:]
            return system + recent
        return messages[-self.keep_last:]


class SummarizeWindow:
    def __init__(self, llm: BaseChatModel, summarize_after: int = 20):
        self.llm = llm
        self.summarize_after = summarize_after
        self._cached_summary: Optional[str] = None
        self._pending_summary: Optional[asyncio.Task] = None

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(messages) <= self.summarize_after:
            return messages
        first = messages[0]
        last_few = messages[-(self.summarize_after - 2):]
        summary = self._cached_summary or "[Context summarized]"
        return [first, HumanMessage(content=f"[Context summary]\n{summary}")] + last_few

    def schedule(self, messages: list[BaseMessage]):
        if len(messages) <= self.summarize_after:
            return
        to_summarize = messages[1:-(self.summarize_after - 2)]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                self._pending_summary = asyncio.create_task(self._summarize_async(to_summarize))
            except RuntimeError:
                pass

    async def _summarize_async(self, messages: list[BaseMessage]):
        conversation = []
        for m in messages:
            role = m.type if hasattr(m, "type") else "unknown"
            content = m.content if isinstance(m.content, str) else str(m.content)[:500]
            conversation.append(f"[{role}]: {content}")
        prompt = (
            "You are a context compression engine. Summarize the following conversation turns "
            "for an AI agent that will continue from this point.\n\n"
            "Requirements:\n"
            "- Preserve ALL key facts, decisions, tool results, and user requirements\n"
            "- Keep tool call parameters and their outputs that are still relevant\n"
            "- Note any pending tasks or incomplete steps\n"
            "- Output concise but complete — aim for 200-400 words\n\n"
            f"Conversation to summarize ({len(messages)} turns):\n"
            + "\n".join(conversation)
        )
        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
            self._cached_summary = (response.content or "")[:2000]
        except Exception as e:
            self._cached_summary = f"[Summary failed: {e}]"


class DropToolOutputWindow:
    def __init__(self, keep_last_tool_results: int = 5):
        self.keep_last_tool_results = keep_last_tool_results

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        result = []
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
