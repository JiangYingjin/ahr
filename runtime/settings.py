"""运行配置 — 无 import-time 副作用的纯数据类。

CLI 用法::

    from runtime.settings import settings, load_env
    load_env()
    print(settings.log_dir)

库消费者用法::

    from runtime.settings import Settings
    from runtime import Runtime

    s = Settings(log_dir=Path("/tmp/my-logs"))
    async with Runtime(settings=s) as rt:
        result = await rt.run("...")
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


_DOTENV_SEARCHED: bool = False


def _search_and_load_dotenv() -> None:
    """搜索 .env 并加载到 os.environ（不覆盖已有值），仅执行一次。"""
    global _DOTENV_SEARCHED
    if _DOTENV_SEARCHED:
        return
    _DOTENV_SEARCHED = True
    root: Path = Path(__file__).resolve().parent.parent
    for candidate in (Path.cwd() / ".env", root / ".env"):
        if candidate.exists():
            _parse_dotenv(candidate)
            return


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


class Settings:
    """可注入的运行时配置。所有路径可在构造时覆盖。

    构造时**不**触发磁盘 I/O，仅读取 os.environ（已由 load_env 填充）和 overrides。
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

    def evolve(self, **overrides: Any) -> Settings:
        """返回一个新 Settings 实例，当前值 + 指定覆盖。"""
        d = dict(self.__dict__)
        d.update(overrides)
        return Settings(**d)


# 全局单例：无 import-time 磁盘 I/O，仅从 os.environ 读取（若已设置）
settings: Settings = Settings()


def load_env(path: str | Path | None = None) -> None:
    """显式加载 .env 并刷新全局 settings 单例。

    通过 in-place 更新 __dict__，使已有 ``from runtime.settings import settings``
    引用也能看到新值。

    由 CLI 入口在启动时调用一次。库消费者如不需要全局单例可跳过。
    """
    if path is not None:
        _parse_dotenv(Path(path))
    else:
        _search_and_load_dotenv()
    fresh: Settings = Settings()
    settings.__dict__.update(fresh.__dict__)
