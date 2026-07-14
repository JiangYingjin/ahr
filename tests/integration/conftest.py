"""pytest fixtures for e2e tests."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from ahr.core.runner import AgentRunner
from harness.events.checkpoint import MockChatModel


@pytest.fixture(scope="session")
def workspace_root(tmp_path_factory) -> Path:
    """A clean temp workspace for file I/O tests."""
    root = tmp_path_factory.mktemp("ahr_e2e_workspace")
    return root


@pytest.fixture
def mock_llm_simple():
    """MockChatModel with 2 canned responses: content only, no tools."""
    return MockChatModel([
        {"content": "Hello! I'm a mock agent.", "tool_calls": []},
    ])


@pytest.fixture
def mock_llm_with_tool():
    """MockChatModel with 3 responses including a tool call."""
    return MockChatModel([
        {"content": "Let me read the file.", "tool_calls": []},
        {"content": "",
         "tool_calls": [{"name": "read_file", "args": {"path": "/etc/hostname"}, "id": "call_1"}]},
        {"content": "Done. The hostname is 'test'.", "tool_calls": []},
    ])


@pytest.fixture
def runner() -> AgentRunner:
    """AgentRunner in normal mode."""
    return AgentRunner(mode="yolo")


@pytest.fixture
def clean_env(monkeypatch):
    """Isolate env vars from the host environment."""
    monkeypatch.setenv("AHR_LOG_DIR", "/tmp/ahr_e2e_logs")
    return monkeypatch
