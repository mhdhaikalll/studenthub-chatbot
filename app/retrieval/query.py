"""Turning a student's question into search parameters (keyword mode).

Keyword search is only as good as the query we send. Upstream, `q` is a
**substring** match on title/description, so:

- "Any CSC584 notes about normalisation?" as a sentence matches nothing;
- even "tagged database" matches nothing, because nothing contains that phrase.

So the planner does three things:

1. pulls out an exact `courseCode` and a `tag` when the question contains them,
2. keeps only meaningful words (a topic, not a sentence),
3. sends the **single most specific keyword** as `q`, because a multi-word
   substring is a stricter AND that usually finds nothing.

Tags are matched against the vocabulary the platform actually stores (verified
against live data: `mobile`, `software-engineering`, `networking`, `ai`,
`web-dev`, `data-science`, `algorithms`, `security`, `machine-learning`,
`devops`, `cybersecurity`, `cloud`, `ui-ux`, `databases`). Plural and singular
are both tried, because the filter upstream is exact.

This module is pure: no I/O, fully testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

STOPWORDS: Final[frozenset[str]] = frozenset(
    """
    a an the and or but if of for to in on at by with from about into over after
    before between during under above below is are was were be been being do does
    did done have has had i me my we our you your he she it they them this that
    these those there here what which who whom whose when where why how any some
    all each every no not can could should would will shall may might must
    please kindly help show find get give tell list look need want like would
    material materials resource resources file files note notes thing things
    something anything everything stuff lot lots
    tagged tag tags labeled labelled category categories
    showing shown display displaying browse see view available listed
    download downloads view open access purchase buy cost point points free
    upload read summarise summarize summary explain describe
    """.split()
)

COURSE_RE: Final = re.compile(r"\b([A-Za-z]{3})\s?(\d{3})([A-Za-z])?\b")
HASH_TAG_RE: Final = re.compile(r"#([A-Za-z0-9][A-Za-z0-9_-]*)")
TAG_PHRASE_RE: Final = re.compile(
    r"\b(?:tagged|tag|tags|category|under)\s*:?\s*([A-Za-z][A-Za-z0-9_-]*)",
    re.IGNORECASE,
)
TAG_SLUG_RE: Final = re.compile(r"\b([a-z]+)-([a-z]+)\b")

# The tag vocabulary observed in live data.
COMMON_TAGS: Final[frozenset[str]] = frozenset(
    """
    mobile software-engineering networking ai web-dev data-science algorithms
    security machine-learning devops cybersecurity cloud ui-ux databases database
    sql programming testing frontend backend
    """.split()
)


def tag_candidates(tag: str | None) -> list[str]:
    """The tag as asked, plus the singular/plural variant the data may use."""
    if not tag:
        return []
    candidates = [tag]
    if f"{tag}s" in COMMON_TAGS:
        candidates.append(f"{tag}s")
    elif tag.endswith("s") and tag[:-1] in COMMON_TAGS:
        candidates.append(tag[:-1])
    return candidates


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """What to send to the platform for one student question."""

    q: str | None = None
    course_code: str | None = None
    tag: str | None = None
    keywords: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        return not (self.q or self.course_code or self.tag)


def plan_query(text: str) -> QueryPlan:
    """Extract a course code, a tag, and one precise keyword."""
    raw = (text or "").strip()
    if not raw:
        return QueryPlan()

    course_code = _course_code(raw)
    tag = _tag(raw)
    words = [word.lower() for word in re.findall(r"[A-Za-z0-9]+", raw)]
    keywords = _keywords(words)

    # A known tag word in the question becomes the tag filter, and stops being a
    # free-text term: a tag filter is exact, a substring search for it is not.
    if tag is None:
        for word in keywords:
            slug = _slug(word)
            plural = f"{slug}s"
            if slug in COMMON_TAGS or plural in COMMON_TAGS:
                tag = slug
            else:
                continue
            keywords = [item for item in keywords if _slug(item) != slug]
            break

    # A keyword that is only part of the tag ("web" for #web-dev) adds noise and a
    # second upstream call, so it is dropped once the tag is known.
    if tag:
        parts = set(re.split(r"[-_ ]+", tag))
        keywords = [word for word in keywords if _slug(word) not in parts]

    return QueryPlan(
        q=_best_term(keywords),
        course_code=course_code,
        tag=tag,
        keywords=tuple(keywords),
    )


def _course_code(raw: str) -> str | None:
    match = COURSE_RE.search(raw)
    if not match:
        return None
    letters, digits, suffix = match.groups()
    return f"{letters.upper()}{digits}{suffix.upper() if suffix else ''}"


def _tag(raw: str) -> str | None:
    hashed = HASH_TAG_RE.search(raw)
    if hashed:
        return _slug(hashed.group(1))
    phrase = TAG_PHRASE_RE.search(raw)
    if phrase:
        candidate = _slug(phrase.group(1))
        if candidate:
            return candidate
    slug = TAG_SLUG_RE.search(raw.lower())
    if slug:
        return f"{slug.group(1)}-{slug.group(2)}"
    return None


def _keywords(words: list[str]) -> list[str]:
    unique: list[str] = []
    for word in words:
        if word in STOPWORDS or _is_course(word) or len(word) < 3:
            continue
        if word not in unique:
            unique.append(word)
    return unique


def _best_term(keywords: list[str]) -> str | None:
    """The longest keyword: usually the most specific noun in the question."""
    if not keywords:
        return None
    return max(keywords, key=len)


def _is_course(word: str) -> bool:
    return bool(re.fullmatch(r"[a-z]{3}\d{3}[a-z]?", word))


def _slug(value: str) -> str:
    slug = value.strip().lower().replace("_", "-")
    slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
    return slug
