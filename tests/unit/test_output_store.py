import pytest
from runtime.core.executor import truncate


def test_short_content_unchanged():
    assert truncate("short text", "echo") == "short text"


def test_truncated_by_chars():
    r = truncate("x" * 20000, "run_bash")
    assert "output truncated" in r


def test_truncated_by_lines():
    lines = [f"line {i}" for i in range(5000)]
    r = truncate("\n".join(lines), "run_bash", max_lines=100, max_chars=999999)
    assert "output truncated" in r


def test_truncate_writes_file(tmp_path):
    from runtime.settings import settings
    log_dir = settings.log_dir
    settings.log_dir = tmp_path / "runs"
    try:
        r = truncate("x" * 20000, "run_bash", max_lines=10, max_chars=100)
        assert "output truncated" in r
        assert list((tmp_path / "tool-output").iterdir())
    finally:
        settings.log_dir = log_dir
