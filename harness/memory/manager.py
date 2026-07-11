"""Memory Manager — dict-based short-term and long-term memory."""


class MemoryManager:
    def __init__(self, thread_id: str = "default"):
        self.thread_id = thread_id
        self._store: dict[str, list[dict]] = {}

    def set_thread(self, thread_id: str):
        self.thread_id = thread_id

    def get_recent(self, thread_id: str = "default", k: int = 5) -> list[str]:
        items = self._store.get(thread_id, [])
        return [i["content"] for i in items[-k:]]

    def store(self, key: str, content: str, metadata: dict = None):
        self._store.setdefault(self.thread_id, []).append(
            {"content": content, "metadata": metadata or {}}
        )

    async def store_memory(self, key: str, content: str, metadata: dict = None):
        self.store(key, content, metadata)

    async def retrieve_memories(self, query: str, k: int = 3) -> list[str]:
        items = self._store.get(self.thread_id, [])
        return [i["content"] for i in items[-k:]]
