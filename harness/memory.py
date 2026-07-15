"""Memory manager — per-thread short-term storage."""


class MemoryManager:
    def __init__(self, thread_id: str = "default"):
        self.thread_id = thread_id
        self._store: dict[str, list[dict]] = {}

    def set_thread(self, thread_id: str):
        self.thread_id = thread_id

    def get_recent(self, thread_id: str = "default", k: int = 5) -> list[str]:
        return [i["content"] for i in self._store.get(thread_id, [])[-k:]]

    def store(self, key: str, content: str, metadata: dict = None):
        self._store.setdefault(self.thread_id, []).append({"content": content, "metadata": metadata or {}})
