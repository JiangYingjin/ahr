from typing import Optional
from langgraph.checkpoint.memory import MemorySaver as ShortTermMemory


class ShortTermMemory:
    def __init__(self):
        self.saver = MemorySaver()

    def get_saver(self) -> MemorySaver:
        return self.saver
