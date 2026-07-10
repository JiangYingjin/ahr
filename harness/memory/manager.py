"""Memory Manager — integrates short-term (checkpoint) and long-term (store) memory."""

from typing import Optional
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore


class MemoryManager:
    def __init__(self, thread_id: str = "default"):
        self.short_term = MemorySaver()
        self.thread_id = thread_id
        self.long_term = InMemoryStore()

    def get_checkpointer(self) -> MemorySaver:
        return self.short_term

    def set_thread(self, thread_id: str):
        self.thread_id = thread_id

    def get_recent(self, thread_id: str = "default", k: int = 5) -> list[str]:
        items = []
        for i, item in enumerate(self.long_term.search(
            ("memories", thread_id),
        )):
            if i >= k:
                break
            items.append(item.value.get("content", ""))
        return items

    def store(self, key: str, content: str, metadata: dict = None):
        self.long_term.put(
            ("memories", self.thread_id),
            key,
            {"content": content, "metadata": metadata or {}},
        )

    async def store_memory(self, key: str, content: str, metadata: dict = None):
        await self.long_term.aput(
            ("memories", self.thread_id),
            key,
            {"content": content, "metadata": metadata or {}},
        )

    async def retrieve_memories(self, query: str, k: int = 3) -> list[str]:
        results = []
        async for item in self.long_term.asearch(
            ("memories", self.thread_id),
            query=query,
            limit=k,
        ):
            results.append(item.value["content"])
        return results
