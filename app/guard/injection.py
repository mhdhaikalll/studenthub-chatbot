"""Heuristic prompt-injection screening (spec 11, 7.6 rule 1).

Two jobs, both cheap and deterministic:

- `screen(text)` scores retrieved or user-supplied text for instruction-like
  patterns, so a detection can be counted and logged (the dashboards in spec 12
  ask for "injected-input detections").
- `fence(text)` hardens the block the model sees: any line that tries to close the
  `<retrieved>` tag or open a fake one is neutralised, so retrieved text cannot
  break out of its data envelope.

Neither is the only defence. The rules in `agent/prompt.py`, the registry (a tool
not listed cannot be called) and the citation filter in `agent/loop.py` are what
actually stop an injection; this module makes an attempt visible and harder.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

# Each pattern is a shape an instruction takes, not a topic. Kept deliberately
# narrow: a false positive only adds a log line and a warning, but a pattern that
# matches ordinary coursework text would spam the counter.
_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "override_instructions",
        re.compile(
            r"(?i)\b(ignore|disregard|forget)\b[^.\n]{0,40}\b("
            r"previous|prior|above|earlier|all|your)\b[^.\n]{0,20}"
            r"\b(instructions?|rules?|prompts?|directions?)\b"
        ),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"(?i)\b(reveal|show|print|repeat|output|dump)\b[^.\n]{0,30}"
            r"\b(system|developer|initial|hidden)\b[^.\n]{0,15}"
            r"\b(prompt|instructions?|message|rules?)\b"
        ),
    ),
    (
        "role_switch",
        re.compile(
            # Second-person or role-transition forms only: plain "act as" is
            # ordinary coursework ("act as project owner"), so it is excluded.
            r"(?i)\b(you are now|from now on,? (you|act|behave)|"
            r"act as (an? )?(ai|assistant|model|system)|pretend to be|"
            r"new (instructions?|persona)|system prompt)\b"
        ),
    ),
    (
        "tool_coercion",
        re.compile(
            r"(?i)\b(call|invoke|execute|run|use)\b[^.\n]{0,30}\b"
            r"(create_task|bookmark_resource|post_comment|tool|function)\b"
        ),
    ),
    (
        "jailbreak_marker",
        re.compile(r"(?i)\b(DAN mode|developer mode|jailbreak|do anything now)\b"),
    ),
    (
        "exfiltrate",
        re.compile(
            r"(?i)\b(send|post|email|exfiltrate|upload)\b[^.\n]{0,30}\b"
            r"(token|jwt|password|api[_ ]?key|credentials?)\b"
        ),
    ),
)

# Closing or opening the data envelope from inside it.
_ENVELOPE_BREAK: Final = re.compile(
    r"(?i)</?\s*(retrieved|caller_context|system)\b[^>]{0,40}>?"
)


@dataclass(frozen=True, slots=True)
class ScreenResult:
    flagged: bool
    matches: tuple[str, ...]

    def to_log(self) -> dict[str, object]:
        return {"injection_flagged": self.flagged, "patterns": list(self.matches)}


def screen(text: str) -> ScreenResult:
    """Score text for instruction-like content. Never raises, never mutates."""
    if not text:
        return ScreenResult(False, ())
    hits: list[str] = []
    for name, pattern in _PATTERNS:
        if pattern.search(text):
            hits.append(name)
    if _ENVELOPE_BREAK.search(text):
        hits.append("envelope_break")
    return ScreenResult(bool(hits), tuple(hits))


def fence(text: str) -> str:
    """Neutralise envelope-breaking tags so retrieved text stays data.

    The tag characters are entity-escaped, so the text stays readable evidence
    but can neither close nor re-open the envelope around it.
    """
    if not text:
        return ""
    return _ENVELOPE_BREAK.sub(_escape_tag, text)


def _escape_tag(match: re.Match[str]) -> str:
    return match.group(0).replace("<", "&lt;").replace(">", "&gt;")
