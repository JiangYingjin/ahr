"""Guardrails: input/output validation, path protection."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any


class InputValidator:
    def validate(self, message: str) -> tuple[bool, str]:
        injections: list[str] = ["ignore previous instructions", "ignore all previous",
                       "ignore all instructions", "you are now", "you are not",
                       "forget everything", "override your", "system prompt:", "new instructions:"]
        for inj in injections:
            if inj in message.lower():
                return False, f"Potential prompt injection detected: '{inj}'"
        return True, ""


class OutputValidator:
    def validate(self, output: str) -> tuple[bool, str]:
        patterns: list[tuple[str, str]] = [(r'api[_-]?key[=:]\s*\w{8,}', "API key leak"),
                     (r'password[=:]\s*\w{4,}', "password leak"),
                     (r'token[=:]\s*\w{8,}', "token leak"),
                     (r'AKIA[0-9A-Z]{16}', "AWS key leak"),
                     (r'sk-[a-zA-Z0-9]{20,}', "OpenAI key leak")]
        for pat, desc in patterns:
            if re.search(pat, output):
                return False, f"Output blocked: {desc}"
        return True, ""


CONFIG_PROTECTED_PATHS: list[str] = [
    str(Path.home() / ".env"), str(Path.home() / ".config" / "agent-harness"),
    str(Path.home() / ".config" / "kilo"), ".env", "pyproject.toml", "kilo.json",
]
PROTECTED_FILE_PATTERNS: list[str] = [r"\.env$", r"\.env\..+$", r"pyproject\.toml$", r"kilo\.json$",
                            r"mcp-config\.json$", r"\.git/config$", r"\.gitignore$", r"\.git/"]


def is_config_protected(path: str) -> bool:
    abs_path: str = str(Path(path).resolve())
    return any(abs_path.startswith(p) for p in CONFIG_PROTECTED_PATHS) or \
           any(re.search(p, path) for p in PROTECTED_FILE_PATTERNS)
