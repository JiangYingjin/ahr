import re
from pathlib import Path


class InputValidator:
    def validate(self, message: str) -> tuple[bool, str]:
        injections = [
            "ignore previous instructions",
            "ignore all previous",
            "ignore all instructions",
            "you are now",
            "you are not",
            "forget everything",
            "override your",
            "system prompt:",
            "new instructions:",
        ]
        msg_lower = message.lower()
        for inj in injections:
            if inj in msg_lower:
                return False, f"Potential prompt injection detected: '{inj}'"
        return True, ""


class OutputValidator:
    def validate(self, output: str) -> tuple[bool, str]:
        patterns = [
            (r'api[_-]?key[=:]\s*\w{8,}', "potential API key leak"),
            (r'password[=:]\s*\w{4,}', "potential password leak"),
            (r'token[=:]\s*\w{8,}', "potential token leak"),
            (r'AKIA[0-9A-Z]{16}', "potential AWS key leak"),
            (r'sk-[a-zA-Z0-9]{20,}', "potential OpenAI key leak"),
        ]
        for pat, desc in patterns:
            if re.search(pat, output):
                return False, f"Output blocked: {desc}"
        return True, ""


# 配置文件保护路径列表
CONFIG_PROTECTED_PATHS = [
    str(Path.home() / ".env"),
    str(Path.home() / ".config" / "agent-harness"),
    str(Path.home() / ".config" / "kilo"),
    ".env",
    "pyproject.toml",
    "kilo.json",
]

PROTECTED_FILE_PATTERNS = [
    r"\.env$", r"\.env\..+$",
    r"pyproject\.toml$",
    r"kilo\.json$",
    r"mcp-config\.json$",
    r"\.git/config$",
]


def is_config_protected(path: str) -> bool:
    """Check if a file path is a protected configuration file."""
    abs_path = str(Path(path).resolve())
    for p in CONFIG_PROTECTED_PATHS:
        if abs_path.startswith(p):
            return True
    for pat in PROTECTED_FILE_PATTERNS:
        if re.search(pat, path):
            return True
    return False

