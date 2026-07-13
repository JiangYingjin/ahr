"""Root-level pytest configuration — shared options and hooks."""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--no-smoke",
        action="store_true",
        default=False,
        help="Skip live LLM smoke tests",
    )
    parser.addoption(
        "--smoke-only",
        action="store_true",
        default=False,
        help="Run only live LLM smoke tests",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "smoke: live LLM smoke test (structure only)")
