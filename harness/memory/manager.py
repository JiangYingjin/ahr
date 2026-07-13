"""记忆管理器 — 基于 dict 的短期和长期记忆。"""


class MemoryManager:
    """记忆管理器：基于线程的短期记忆存储与检索。"""

    def __init__(self, thread_id: str = "default"):
        self.thread_id = thread_id
        self._store: dict[str, list[dict]] = {}

    def set_thread(self, thread_id: str):
        """设置当前线程 ID。"""
        self.thread_id = thread_id

    def get_recent(self, thread_id: str = "default", k: int = 5) -> list[str]:
        """获取指定线程最近 k 条记忆。"""
        items = self._store.get(thread_id, [])
        return [i["content"] for i in items[-k:]]

    def store(self, key: str, content: str, metadata: dict = None):
        """存储一条记忆到当前线程。"""
        self._store.setdefault(self.thread_id, []).append(
            {"content": content, "metadata": metadata or {}}
        )

    async def store_memory(self, key: str, content: str, metadata: dict = None):
        """异步存储记忆，委托给 store。"""
        self.store(key, content, metadata)

    async def retrieve_memories(self, query: str, k: int = 3) -> list[str]:
        """根据查询检索最近的记忆（暂忽略 query，返回最近 k 条）。"""
        items = self._store.get(self.thread_id, [])
        return [i["content"] for i in items[-k:]]
