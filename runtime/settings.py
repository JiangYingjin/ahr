"""运行配置 — 单一事实来源。

启动时加载 .env → os.environ，然后从 os.environ 读取所有配置项。
所有消费者统一 from runtime.settings import settings。"""
from __future__ import annotations

import os
from pathlib import Path


# ── .env 加载 ──────────────────────────────────────────


def _load_dotenv() -> None:
    """搜索 .env（cwd → 项目根 → 祖先），加载到 os.environ（不覆盖已有值）。"""
    root: Path = Path(__file__).resolve().parent.parent
    for candidate in (Path.cwd() / ".env", root / ".env"):
        if candidate.exists():
            _parse_dotenv(candidate)
            return
    # fallback: 项目根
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
    """Flat settings — 所有配置项展开为实例属性。

    优先从 os.environ 读取（若存在），否则使用硬默认值。
    """

    # ── LLM ────────────────────────────────────────
    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_api_base: str = os.environ.get("OPENAI_API_BASE", "")
    model_name: str = os.environ.get("MODEL_NAME", "")

    # ── 路径（硬默认值，极少需要覆盖） ────────────────
    log_dir: Path = Path.home() / "log" / "ahr" / "runs"
    cache_dir: Path = Path.home() / ".cache" / "ahr"
    workspace: Path = Path.home() / ".local" / "share" / "ahr" / "workspace"
    mcp_config: Path = Path.home() / ".config" / "ahr" / "mcp.json"
    config_path: Path = Path.home() / ".config" / "ahr" / "config.json"

    # ── AHR 指令与技能 ────────────────────────────
    ahr_dir: Path = Path.home() / ".ahr"
    agents_path: Path = ahr_dir / "AGENTS.md"
    skills_dir: Path = ahr_dir / "skills"

    # ── 行为 ──────────────────────────────────────
    default_mode: str = "yolo"


settings: Settings = Settings()
