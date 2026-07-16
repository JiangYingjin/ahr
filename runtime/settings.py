"""运行配置 — 单一事实来源。

启动时加载 .env → os.environ，然后从 os.environ 读取所有配置项。
CLI 消费者统一 from runtime.settings import settings。
库消费者可构造 Settings(log_dir=Path("/tmp/my-logs")) 注入自定义路径。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


# ── .env 加载 ──────────────────────────────────────────


def _load_dotenv() -> None:
    """搜索 .env（cwd → 项目根 → 祖先），加载到 os.environ（不覆盖已有值）。"""
    root: Path = Path(__file__).resolve().parent.parent
    for candidate in (Path.cwd() / ".env", root / ".env"):
        if candidate.exists():
            _parse_dotenv(candidate)
            return
    p: Path = root / ".env"
    if p.exists():
        _parse_dotenv(p)


def _parse_dotenv(path: Path) -> None:
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    except OSError:
        pass


_load_dotenv()


# ── Settings ──────────────────────────────────────────


class Settings:
    """可注入的运行时配置。所有路径可在构造时覆盖。

    CLI 使用::

        from runtime.settings import settings
        print(settings.log_dir)

    库消费者::

        from runtime.settings import Settings
        settings = Settings(log_dir=Path("/tmp/my-logs"))
    """

    def __init__(self, **overrides: Any) -> None:
        # ── LLM ─────────────────────────────────────
        self.openai_api_key: str = overrides.get("openai_api_key", os.environ.get("OPENAI_API_KEY", ""))
        self.openai_api_base: str = overrides.get("openai_api_base", os.environ.get("OPENAI_API_BASE", ""))
        self.model_name: str = overrides.get("model_name", os.environ.get("MODEL_NAME", ""))

        # ── 路径 ─────────────────────────────────────
        self.log_dir: Path = overrides.get("log_dir", Path.home() / "log" / "ahr" / "runs")
        self.cache_dir: Path = overrides.get("cache_dir", Path.home() / ".cache" / "ahr")
        self.workspace: Path = overrides.get("workspace", Path.home() / ".local" / "share" / "ahr" / "workspace")
        self.mcp_config: Path = overrides.get("mcp_config", Path.home() / ".config" / "ahr" / "mcp.json")
        self.config_path: Path = overrides.get("config_path", Path.home() / ".config" / "ahr" / "config.json")

        # ── AHR 指令与技能 ───────────────────────────
        self.ahr_dir: Path = overrides.get("ahr_dir", Path.home() / ".ahr")
        self.agents_path: Path = overrides.get("agents_path", self.ahr_dir / "AGENTS.md")
        self.skills_dir: Path = overrides.get("skills_dir", self.ahr_dir / "skills")

        # ── 行为 ─────────────────────────────────────
        self.default_mode: str = overrides.get("default_mode", "yolo")


settings: Settings = Settings()
