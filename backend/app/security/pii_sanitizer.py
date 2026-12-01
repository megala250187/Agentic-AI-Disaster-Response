"""PII redaction and prompt-injection isolation for untrusted text inputs."""

import re

_PHONE_RE = re.compile(r"(?:\+?91[\s-]?)?[6-9]\d{9}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_INJECTION_PATTERNS = re.compile(
    r"(?i)(ignore\s+(?:all\s+)?previous\s+instructions|system\s*:|assistant\s*:|<\|.*?\|>)"
)


def sanitize_untrusted_text(text: str) -> str:
    """Redact common PII and neutralize prompt-injection control phrases."""
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _AADHAAR_RE.sub("[REDACTED_ID]", redacted)
    redacted = _INJECTION_PATTERNS.sub("[FILTERED_DIRECTIVE]", redacted)
    return redacted.strip()
