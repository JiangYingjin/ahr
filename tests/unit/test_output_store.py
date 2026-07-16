from runtime.core.executor import truncate


def test_short_content_unchanged():
    assert truncate("short text", "echo") == "short text"


def test_long_lines_truncated():
    lines = [f"line {i}" for i in range(5000)]
    r = truncate("\n".join(lines), "run_bash", max_lines=100, max_bytes=999999)
    assert "output truncated" in r
    assert "line 0" in r
    assert "line 4999" in r


def test_large_bytes_truncated():
    r = truncate("x" * 200000, "run_bash", max_lines=999999, max_bytes=100)
    assert "output truncated" in r


def test_truncate_writes_file(tmp_path):
    from runtime.settings import settings
    log_dir = settings.log_dir
    settings.log_dir = tmp_path / "runs"
    try:
        r = truncate("x" * 200000, "run_bash", max_lines=10, max_bytes=100)
        assert "output truncated" in r
        assert list((tmp_path / "tool-output").iterdir())
    finally:
        settings.log_dir = log_dir
