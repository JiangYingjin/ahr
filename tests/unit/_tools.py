"""Shared @tool functions for unit tests."""

from runtime.core.types import tool


@tool
def echo(text: str) -> str:
    """Echo the input text."""
    return f"echo: {text}"


@tool
def failing_tool() -> str:
    """Always fails."""
    raise ValueError("intentional failure")


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b
