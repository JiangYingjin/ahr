import asyncio
from typing import Any

from harness.core.types import BaseMessage, HumanMessage, SystemMessage


class SlidingWindow:
    """滑动窗口策略：保留最近的 N 条消息，可选保留系统消息。"""

    def __init__(self, keep_last: int = 30, keep_system: bool = True):
        self.keep_last = keep_last
        self.keep_system = keep_system

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """应用滑动窗口裁剪：保留系统消息（如有）和最近 N 条消息。"""
        if len(messages) <= self.keep_last:
            return messages
        if self.keep_system:
            system = [m for m in messages if m.type == "system"]
            recent = messages[-self.keep_last:]
            return system + recent
        return messages[-self.keep_last:]


class SummarizeWindow:
    """摘要窗口策略：用 LLM 对历史对话生成摘要，替换中间消息。"""

    def __init__(self, llm: Any, summarize_after: int = 20):
        self.llm = llm
        self.summarize_after = summarize_after
        self._cached_summary: Optional[str] = None
        self._pending_summary: Optional[asyncio.Task] = None

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """应用摘要策略：将中间消息替换为缓存摘要。"""
        if len(messages) <= self.summarize_after:
            return messages
        first = messages[0]
        last_few = messages[-(self.summarize_after - 2):]
        summary = self._cached_summary or "[Context summarized]"
        return [first, HumanMessage(content=f"[Context summary]\n{summary}")] + last_few

    def schedule(self, messages: list[BaseMessage]):
        """安排异步摘要任务（在不阻塞主循环的情况下触发）。"""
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
        """异步执行 LLM 摘要：构造提示，调用 LLM，缓存结果。"""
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
    """丢弃工具输出策略：仅保留最近 N 条工具结果，其余截断。"""

    def __init__(self, keep_last_tool_results: int = 5):
        self.keep_last_tool_results = keep_last_tool_results

    def apply(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """应用丢弃策略：反向遍历，超出保留条数的工具消息标记为已截断。"""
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
