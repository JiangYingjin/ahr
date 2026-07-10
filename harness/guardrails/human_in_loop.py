from typing import Optional
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AIMessage


def add_human_approval(
    graph: StateGraph,
    node_name: str = "human_approval",
    before_node: str = "tools",
    prompt: str = "Approve the next tool call? (y/n): ",
) -> StateGraph:
    def _human_gate(state):
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not getattr(last, "tool_calls", None):
            return "continue"
        msg = f"\n[HITL] Agent wants to call: {[(tc['name'], tc['args']) for tc in last.tool_calls]}"
        msg += f"\n{prompt}"
        print(msg)
        choice = input().strip().lower()
        while choice not in ("y", "n", "yes", "no"):
            choice = input("Please enter y/n: ").strip().lower()
        if choice in ("n", "no"):
            return "reject"
        return "continue"

    graph.add_node(node_name, _human_gate)
    graph.add_edge(START, node_name)
    graph.add_conditional_edges(
        node_name,
        lambda s: "tools" if s.get("_gate_decision", "continue") == "continue" else END,
    )
    return graph


def auto_approve(state) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        tool_names = [tc["name"] for tc in last.tool_calls]
        safe_tools = {"read_file", "list_directory", "web_search", "get_workspace_info", "get_current_time"}
        if all(t in safe_tools for t in tool_names):
            return "continue"
        print(f"[HITL] Approve tools: {tool_names}? (y/n): ")
        choice = input().strip().lower()
        return "continue" if choice in ("y", "yes") else "reject"
    return "continue"
