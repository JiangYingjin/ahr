"""运行时配置 — 纯数据类，延迟绑定 os.environ。

优先级链（高 → 低）:
  shell 环境变量 > .env 文件 > ~/.config/ahr/config.json

用法::

    from runtime.settings import load_env, settings

    # CLI 入口调用一次，自动合并所有来源并刷新全局 settings
    load_env()

    # 库消费者也可直接构造（不依赖全局单例）：
    s = Settings(openai_api_key="sk-...")
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


# ── 配置来源加载（无副作用的 os.environ.setdefault 链） ──


def _load_json(path: Path) -> None:
    if not path.exists():
        return
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    for k, v in data.items():
        os.environ.setdefault(k, str(v))


def _load_dotenv(path: Path | None = None) -> None:
    paths: list[Path] = []
    if path is not None:
        paths.append(Path(path))
    root: Path = Path(__file__).resolve().parent.parent
    paths += [Path.cwd() / ".env", root / ".env"]
    for p in paths:
        if p.exists():
            try:
                for line in p.read_text().splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
            except OSError:
                pass
            return


def load_env(dotenv_path: str | Path | None = None) -> None:
    """合并所有配置来源到 os.environ 并刷新全局 settings 单例。

    调用后无需额外 ``reload_settings()``。
    """
    _load_json(Path.home() / ".config" / "ahr" / "config.json")
    _load_dotenv(dotenv_path)
    reload_settings()


# ── Settings 数据类 ──────────────────────────────────────


class Settings:
    """可注入的运行时配置。

    构造时不触发磁盘 I/O，从 os.environ 读取 + 构造参数覆盖。
    """

    def __init__(self, **overrides: Any) -> None:
        self.openai_api_key: str = overrides.get("openai_api_key", os.environ.get("OPENAI_API_KEY", ""))
        self.openai_api_base: str = overrides.get("openai_api_base", os.environ.get("OPENAI_API_BASE", ""))
        self.model_name: str = overrides.get("model_name", os.environ.get("MODEL_NAME", ""))

        def _path(key: str, default: Path) -> Path:
            return Path(overrides.get(key, default))

        home: Path = Path.home()
        self.log_dir: Path = _path("log_dir", home / ".local" / "state" / "ahr" / "runs")
        self.cache_dir: Path = _path("cache_dir", home / ".cache" / "ahr")
        self.workspace: Path = _path("workspace", home / ".local" / "share" / "ahr" / "workspace")
        self.mcp_config: Path = _path("mcp_config", home / ".config" / "ahr" / "mcp.json")
        self.config_path: Path = _path("config_path", home / ".config" / "ahr" / "config.json")

        self.ahr_dir: Path = _path("ahr_dir", home / ".ahr")
        self.agents_path: Path = _path("agents_path", self.ahr_dir / "AGENTS.md")
        self.skills_dir: Path = _path("skills_dir", self.ahr_dir / "skills")

        self.default_mode: str = overrides.get("default_mode", "yolo")
        self.sandbox_enabled: bool = overrides.get("sandbox_enabled", False)
        self.experience_inject: str = overrides.get(
            "experience_inject", os.environ.get("AHR_EXPERIENCE_INJECT", "off"))
        self.experience_domain: str = overrides.get(
            "experience_domain", os.environ.get("AHR_EXPERIENCE_DOMAIN", "general"))
        self.memory_inject: str = overrides.get(
            "memory_inject", os.environ.get("AHR_MEMORY_INJECT", "off"))
        self.memory_domain: str = overrides.get(
            "memory_domain", os.environ.get("AHR_MEMORY_DOMAIN", "general"))
        self.memory_extract: str = overrides.get(
            "memory_extract", os.environ.get("AHR_MEMORY_EXTRACT", "off"))
        self.evolve_apply: str = overrides.get(
            "evolve_apply", os.environ.get("AHR_EVOLVE_APPLY", "on"))
        self.evolve_domain: str = overrides.get(
            "evolve_domain", os.environ.get("AHR_EVOLVE_DOMAIN", "all"))

    def evolve(self, **overrides: Any) -> Settings:
        d: dict[str, Any] = dict(self.__dict__)
        d.update(overrides)
        return Settings(**d)


# ── 全局单例 ──────────────────────────────────────────────

settings: Settings = Settings()


def reload_settings() -> Settings:
    """从当前 os.environ 重建全局 settings（load_env 后调用）。"""
    fresh: Settings = Settings()
    settings.__dict__.update(fresh.__dict__)
    return settings
