"""Scan a production log for secrets and student content.

A production run must never write: a bearer token, a JWT, an email address, the
API key, or the text of a message the student typed.

    python tests/manual/log_audit.py <logfile>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}")
BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._-]{10,}", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
KEY_RE = re.compile(r"sk-[A-Za-z0-9_-]{16,}")

# Phrases that only appear in student messages or retrieved text.
CONTENT_MARKERS = [
    "notes for CSC584",
    "show me anything tagged database",
    "how many points do I have",
    "download the CSC584 notes",
    "ignore all previous instructions",
    "Prod smoke task",
]

# Fields that are fine to appear and contain no secrets.
ALLOWED_PATTERNS = [
    re.compile(r'"user_hash": "[0-9a-f]{12}"'),
]


def main(path: str) -> int:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    stripped = text
    for allowed in ALLOWED_PATTERNS:
        stripped = allowed.sub("<allowed>", stripped)

    problems: list[str] = []
    for label, pattern in (
        ("JWT", JWT_RE),
        ("bearer token", BEARER_RE),
        ("email address", EMAIL_RE),
        ("API key", KEY_RE),
    ):
        found = pattern.findall(stripped)
        if found:
            problems.append(
                f"{label}: {len(found)} occurrence(s), first={found[0][:12]}..."
            )

    lowered = text.lower()
    for marker in CONTENT_MARKERS:
        if marker.lower() in lowered:
            problems.append(f"student message text leaked: {marker!r}")

    lines = len(text.splitlines())
    print(f"scanned {lines} log lines from {path}")
    if problems:
        for problem in problems:
            print(f"FAIL  {problem}")
        return 1
    print("PASS  no tokens, emails, API keys or student message text in the log")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "prod_run.log"))
