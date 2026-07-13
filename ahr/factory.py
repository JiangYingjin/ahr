"""运行时构建器 — 带缓存和延迟导入的 Agent 构造。

委托给 ahr.core.builder.RuntimeBuilder，保留 lru_cache 接口。"""

import functools
import hashlib
import os
import sys
from pathlib import Path


CACHE_DIR = Path(os.environ.get("AHR_CACHE_DIR", str(Path.home() / ".cache" / "ahr")))
"""缓存目录，默认 ~/.cache/ahr，可通过 AHR_CACHE_DIR 环境变量覆盖。"""


def _modules_warmed() -> bool:
    """检查必需的模块是否已导入（预热检测）。"""
    required = {"httpx", "harness"}
    return all(m in sys.modules for m in required)


def _env_key() -> str:
    """生成 .env 文件的缓存键（MD5 前 12 位），用于区分不同环境配置。"""
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        return hashlib.md5(env_path.read_bytes()).hexdigest()[:12]
    return "default"


@functools.lru_cache(maxsize=4)
def _build_runtime_once(env_key: str = "", mode: str = "yolo"):
    """构建并缓存 Agent 运行时。结果会被 lru_cache 缓存（最多 4 份）。"""
    from ahr.core.builder import RuntimeBuilder
    return RuntimeBuilder(mode=mode).build()


def build_runtime(llm_override=None, mode: str = "yolo"):
    """构建 Agent 运行时。mode: yolo | plan | ask。"""
    if llm_override is not None:
        from ahr.core.builder import RuntimeBuilder
        return RuntimeBuilder(mode=mode).build_for_replay(llm_override)
    env_key = _env_key()
    return _build_runtime_once(env_key, mode)
