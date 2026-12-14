"""Shared tool primitives, kept free of handlers.

Split out so the handlers can live in their own modules without importing
`tools.py` (which imports them), avoiding a circular import. `tools.py`
re-exports everything here, so existing imports keep working.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agent.messages import Citation
from app.clients.errors import ErrorInfo
from app.clients.personal import PersonalClient
from app.clients.studenthub import StudentHubClient


class Risk(str, Enum):
    READ_PUBLIC = "read_public"
    READ_PRIVATE = "read_private"
    WRITE = "write"


class ToolResult(BaseModel):
    """The section 6.4 envelope. `data` is always a list so shapes stay uniform."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    data: list[dict[str, Any]] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    citations: list[Citation] = Field(default_factory=list)
    error: ErrorInfo | None = None


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Per-turn context. The bearer lives here only, never in a prompt."""

    token: str
    client: StudentHubClient
    # P3 personal tools read /users/me, /planner, /notifications, /mentoring.
    # Optional so read-only callers can construct a context without it.
    personal: PersonalClient | None = None

    def __repr__(self) -> str:
        return f"ToolContext(client={self.client!r})"

    def require_personal(self, tool: str) -> PersonalClient:
        if self.personal is None:
            raise RuntimeError(f"{tool} needs a personal client")
        return self.personal


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    risk: Risk
    schema: dict[str, Any]
    handler: Any  # Callable[[ToolContext, dict[str, Any]], Awaitable[ToolResult]]
    upstream: Literal["GET"]
    path_template: str

    def validate_args(self, args: dict[str, Any]) -> dict[str, Any]:
        """Reject unknown arguments before they reach a client method."""
        allowed = set(self.schema["parameters"].get("properties", {}))
        unknown = set(args) - allowed
        if unknown:
            raise ValueError(f"unexpected arguments for {self.name}: {sorted(unknown)}")
        required = set(self.schema["parameters"].get("required", []))
        missing = required - set(args)
        if missing:
            raise ValueError(f"missing arguments for {self.name}: {sorted(missing)}")
        return args
