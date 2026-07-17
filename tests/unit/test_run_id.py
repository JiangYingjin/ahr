"""make_run_id / new_run_dir(custom) — 最小正交覆盖。"""

import re

from runtime.events.store import make_run_id, new_run_dir


def test_make_run_id_format():
    rid = make_run_id()
    assert rid.startswith("run-")
    assert "_" not in rid
    assert re.match(r"^run-\d{8}-\d{6}-\d{6}$", rid)


def test_new_run_dir_accepts_any_string(tmp_path):
    from runtime.settings import settings as _s
    orig, _s.log_dir = _s.log_dir, tmp_path
    try:
        d = new_run_dir("my-custom-run")
        assert d.name == "my-custom-run" and d.exists()
    finally:
        _s.log_dir = orig
