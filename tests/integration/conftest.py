"""pytest fixtures for e2e tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from runtime.core.agent import AgentRuntime
from runtime.factory import build_runtime
from runtime.core.mock_llm import MockLLMClient


@pytest.fixture(scope="session")
def workspace_root(tmp_path_factory) -> Path:
    """A clean temp workspace for file I/O tests."""
    root = tmp_path_factory.mktemp("ahr_e2e_workspace")
    return root


@pytest.fixture
def mock_llm_simple():
    """MockLLMClient with 2 canned responses: content only, no tools."""
    return MockLLMClient([
        {"content": "Hello! I'm a mock agent.", "tool_calls": []},
    ])


@pytest.fixture
def mock_llm_with_tool():
    """MockLLMClient with 3 responses including a tool call."""
    return MockLLMClient([
        {"content": "Let me read the file.", "tool_calls": []},
        {"content": "",
         "tool_calls": [{"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "call_1"}]},
        {"content": "Done. The hostname is 'test'.", "tool_calls": []},
    ])


@pytest.fixture
def runner(mock_llm_simple) -> AgentRuntime:
    """Runtime instance for integration tests (uses mock LLM)."""
    return build_runtime(llm_override=mock_llm_simple, mode="yolo")


@pytest.fixture
def clean_env(monkeypatch):
    """Isolate env vars from the host environment."""
    from runtime.settings import settings
    settings.log_dir = Path("/tmp/ahr_e2e_logs")
    return monkeypatch
