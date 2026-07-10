from typing import TypedDict, Annotated, Sequence, Any
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    task: str
    step_count: int
    total_tokens: int
    tool_results: list[dict]
    errors: list[str]
