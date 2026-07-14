"""Root-level pytest configuration — shared options and hooks."""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--smoke",
        choices=["skip", "only", "all"],
        default="skip",
        help="smoke=skip: skip live LLM tests (default); "
             "smoke=only: run only smoke tests; smoke=all: run everything",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "smoke: live LLM smoke test (structure only)")


def pytest_collection_modifyitems(config, items):
    smoke = config.getoption("--smoke")
    for item in items:
        is_smoke = "smoke" in item.keywords
        if smoke == "skip" and is_smoke:
            item.add_marker(pytest.mark.skip(reason="skipped with --smoke=skip"))
        if smoke == "only" and not is_smoke:
            item.add_marker(pytest.mark.skip(reason="only running smoke tests with --smoke=only"))
