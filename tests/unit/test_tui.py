"""REPL 入口测试。"""
from ahr.tui import BANNER, _current_mode


def test_banner_contains_ahr():
    assert "AHR" in BANNER.renderable


def test_default_mode():
    mode = _current_mode()
    assert mode in ("yolo", "plan", "ask")
