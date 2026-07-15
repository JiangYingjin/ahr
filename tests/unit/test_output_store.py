"""Tool output store: truncation, file writing, cleanup."""

from harness.tools.output_store import truncate, cleanup


def test_short_content_unchanged():
    r = truncate("short text", "echo", "c1")
    assert r == "short text"


def test_long_lines_truncated():
    lines = [f"line {i}" for i in range(5000)]
    r = truncate("\n".join(lines), "run_bash", "c2", max_lines=100, max_bytes=999999)
    assert "output truncated" in r
    assert "line 0" in r
    assert "line 4999" in r


def test_large_bytes_truncated():
    big = "x" * 200000
    r = truncate(big, "run_bash", "c3", max_lines=999999, max_bytes=100)
    assert "output truncated" in r


def test_cleanup(tmp_path):
    import os
    os.environ["AHR_LOG_DIR"] = str(tmp_path)
    big = "x" * 200000
    truncate(big, "run_bash", "c4", max_lines=10, max_bytes=100)
    # All files freshly written, cleanup with 0 days should remove them
    removed = cleanup(max_age_days=0)
    assert removed >= 2
