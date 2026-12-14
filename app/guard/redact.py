"""Log redaction. Keys are scrubbed before a record is rendered.

Invariant (AGENTS.md §2.3): tokens are never logged. This runs as a structlog
processor so it cannot be bypassed by a new call site that logs a request dict.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping
from typing import Any, Final

REDACTED: Final = "[REDACTED]"

# Matched case-insensitively against the dict key at any depth.
SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "authorization",
        "auth",
        "bearer",
        "token",
        "access_token",
        "refresh_token",
        "enc_token",
        "jwt",
        "cookie",
        "set-cookie",
        "api_key",
        "apikey",
        "llm_api_key",
        "jwt_secret",
        "session_key",
        "password",
        "email",
        "studentid",
        "student_id",
    }
)

_BEARER_RE: Final = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]+=*")
_JWT_RE: Final = re.compile(
    r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b"
)
_EMAIL_RE: Final = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _is_sensitive(key: object) -> bool:
    return isinstance(key, str) and key.strip().lower() in SENSITIVE_KEYS


def scrub_value(value: str) -> str:
    """Strip bearer tokens, JWTs and email addresses out of free text."""
    value = _BEARER_RE.sub(r"\1 " + REDACTED, value)
    value = _JWT_RE.sub(REDACTED, value)
    return _EMAIL_RE.sub(REDACTED, value)


def scrub(obj: Any) -> Any:
    """Recursively redact sensitive keys and inline secrets."""
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for key, value in obj.items():
            cleaned[str(key)] = REDACTED if _is_sensitive(key) else scrub(value)
        return cleaned
    if isinstance(obj, list | tuple | set):
        return [scrub(item) for item in obj]
    if isinstance(obj, str):
        return scrub_value(obj)
    return obj


def redacting_processor(
    _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: scrub the event dict in place."""
    cleaned = scrub(dict(event_dict))
    event_dict.clear()
    event_dict.update(cleaned)
    return event_dict
