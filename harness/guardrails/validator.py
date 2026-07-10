import re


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
