"""One LLM interface: the provider stays a configuration change (plan 2.1)."""

from __future__ import annotations

from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class ToolCall:
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = "{}"


@dataclass
class Completion:
    """The result of one `stream()` call."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: Literal["stop", "tool_calls", "length", "error"] = "stop"


class LLMError(Exception):
    """The provider failed. Streams are not retried: they are not idempotent."""


class LLMClient(Protocol):
    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        timeout: float,
        max_tokens: int,
        model: str | None = None,
    ) -> AsyncIterable[str | Completion]:
        """Yield text deltas, then exactly one terminal `Completion`."""
        ...

    def count_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Input token count for the per-turn cap (§8.2)."""
        ...
