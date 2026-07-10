"""Get LLM instance configured from .env variables."""

import os
from pathlib import Path
from langchain_openai import ChatOpenAI

ENV_KEYS = {
    "OPENAI_API_KEY": "API key",
    "OPENAI_API_BASE": "API base URL (OpenAI-compatible)",
    "MODEL_NAME": "Model name (OpenAI-compatible)",
}


def _load_env():
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def get_llm(model: str | None = None, temperature: float = 0) -> ChatOpenAI:
    _load_env()
    missing = [f"  {k}: {ENV_KEYS[k]}" for k in ENV_KEYS if k not in os.environ]
    if missing:
        print("=" * 60)
        print("  Missing required environment variables (create .env or export):")
        print()
        for line in missing:
            print(line)
        print("=" * 60)
        raise SystemExit(1)
    return ChatOpenAI(
        model=model or os.environ["MODEL_NAME"],
        temperature=temperature,
        openai_api_key=os.environ["OPENAI_API_KEY"],
        openai_api_base=os.environ["OPENAI_API_BASE"],
    )
