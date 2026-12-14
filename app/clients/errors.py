"""Typed upstream failures.

Nothing from `httpx` may escape to the SSE layer (AGENTS.md §4.1), so the client
translates every transport and status failure into one of these. The shapes
mirror `backend-v2/src/common/swagger/error-response.dto.ts`.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorCode(str, Enum):
    AUTH_EXPIRED = "AUTH_EXPIRED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    VALIDATION = "VALIDATION"
    THROTTLED = "THROTTLED"
    UPSTREAM_UNAVAILABLE = "UPSTREAM_UNAVAILABLE"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    TOOL_TIMEOUT = "TOOL_TIMEOUT"


class ErrorInfo(BaseModel):
    """The `error` member of the §6.4 tool-result envelope."""

    model_config = ConfigDict(frozen=True)

    code: ErrorCode
    userMessage: str = Field(min_length=1)


class NestEnvelope(BaseModel):
    """Nest standard error body: `{statusCode, message: str | str[], error?}`."""

    model_config = ConfigDict(frozen=True)

    statusCode: int | None = None
    message: str | list[str] | None = None
    error: str | None = None
    required: int | None = None
    balance: int | None = None
    level: int | None = None
    duplicates: list[dict[str, Any]] | None = None


class UpstreamError(Exception):
    """Base for every failure talking to StudentHub."""

    code: ErrorCode = ErrorCode.UPSTREAM_UNAVAILABLE
    user_message = "The StudentHub service is unavailable right now. Try again shortly."

    def __init__(
        self,
        status: int | None,
        body: NestEnvelope | None = None,
        *,
        detail: str | None = None,
    ) -> None:
        self.status = status
        self.body = body
        self.detail = detail
        super().__init__(f"{self.__class__.__name__}(status={status})")

    def info(self) -> ErrorInfo:
        return ErrorInfo(code=self.code, userMessage=self.user_message)


class AuthExpired(UpstreamError):
    """401: revoked (`ver` mismatch), suspended, unverified, or expired."""

    code = ErrorCode.AUTH_EXPIRED
    user_message = "Your session has expired. Please sign in again."


class Forbidden(UpstreamError):
    code = ErrorCode.FORBIDDEN
    user_message = "Your account is not allowed to do that."


class NotFound(UpstreamError):
    code = ErrorCode.NOT_FOUND
    user_message = "That item could not be found."


class ValidationFailed(UpstreamError):
    code = ErrorCode.VALIDATION
    user_message = "The StudentHub API rejected that request."


class Throttled(UpstreamError):
    """429 from the platform's global ThrottlerGuard."""

    code = ErrorCode.THROTTLED
    user_message = "That is too many requests right now. Try again in a minute."


class PaymentRequired(UpstreamError):
    """402. Must never occur: no download tool exists (invariant §2.4)."""

    code = ErrorCode.FORBIDDEN
    user_message = "That action is not something I can do for you."


class UpstreamUnavailable(UpstreamError):
    code = ErrorCode.UPSTREAM_UNAVAILABLE


class ToolTimedOut(UpstreamError):
    code = ErrorCode.TOOL_TIMEOUT
    user_message = "That took too long. Try again, or narrow the question."


def parse_envelope(payload: Any) -> NestEnvelope | None:
    if not isinstance(payload, dict):
        return None
    try:
        return NestEnvelope.model_validate(payload)
    except ValueError:
        return None


def error_from_status(status: int, payload: Any) -> UpstreamError:
    """Map an upstream status onto the typed error the loop understands."""
    # Local import: obs.metrics must not be an import-time dependency of these
    # error types, which the ingest CLI also uses.
    from app.obs.metrics import record_upstream_error

    record_upstream_error(status)
    envelope = parse_envelope(payload)
    if status == 401:
        return AuthExpired(status, envelope)
    if status == 402:
        return PaymentRequired(status, envelope)
    if status == 403:
        return Forbidden(status, envelope)
    if status == 404:
        return NotFound(status, envelope)
    if status == 409:
        # Duplicate uploads are the only 409; the bot cannot upload, so treat it
        # as a generic conflict rather than a write success.
        return ValidationFailed(status, envelope)
    if status == 429:
        return Throttled(status, envelope)
    if 400 <= status < 500:
        return ValidationFailed(status, envelope)
    return UpstreamUnavailable(status, envelope)
