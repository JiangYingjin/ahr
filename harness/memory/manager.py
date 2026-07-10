from typing import Optional
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore


class MemoryManager:
    def __init__(self, thread_id: str = "default"):
        self.short_term = MemorySaver()
        self.thread_id = thread_id
        self._store = None

    def get_checkpointer(self) -> MemorySaver:
        return self.short_term

    def set_thread(self, thread_id: str):
        self.thread_id = thread_id

    async def store_memory(self, key: str, content: str, metadata: dict = None):
        if self._store is None:
            return
        await self._store.aput(
            ("memories", self.thread_id),
            key,
            {"content": content, "metadata": metadata or {}},
        )

    async def retrieve_memories(self, query: str, k: int = 3) -> list[str]:
        if self._store is None:
            return []
        results = []
        async for item in self._store.asearch(
            ("memories", self.thread_id),
            query=query,
            limit=k,
        ):
            results.append(item.value["content"])
        return results
