"""Unit-test-level fixtures — pure logic, no filesystem I/O."""

from __future__ import annotations

import pytest
from tests.unit._tools import echo, failing_tool, add
from runtime.core.executor import ToolExecutor


@pytest.fixture
def executor():
    return ToolExecutor([echo, failing_tool, add])
