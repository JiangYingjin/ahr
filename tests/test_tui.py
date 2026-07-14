"""TUI 已被归档。见 /tmp/ahr-tui-archive.tar.gz"""


def test_tui_archived():
    """验证 TUI 命令给出正确的归档提示。"""
    import subprocess
    result = subprocess.run(["ahr", "tui"], capture_output=True, text=True)
    assert "archived" in result.stderr.lower()
