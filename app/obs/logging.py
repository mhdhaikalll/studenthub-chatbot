"""structlog configuration. JSON in every environment, redacted at the source.

Every turn binds `turn_id` (AGENTS.md §4.3); this module cannot enforce that, so
call sites bind it with `structlog.contextvars.bind_contextvars`.
"""

from __future__ import annotations

import logging
import re
import sys

import structlog

from app.guard.redact import redacting_processor

# `/chat/session/<id>` may appear in any log line, including access logs.
_SESSION_PATH_RE = re.compile(r"(/chat/session/)[A-Za-z0-9_-]+")

LOGGER = structlog.get_logger("app")


def bind_contextvars(**kwargs: object) -> None:
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_contextvars() -> None:
    structlog.contextvars.clear_contextvars()


def configure_logging(level: str = "INFO", *, json_logs: bool = True) -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
        force=True,
    )

    # Keys beyond these are scrubbed but kept: a naive allow-list would silently
    # drop `turn_id`, which every turn must carry.
    shared: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        redacting_processor,
    ]
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[*shared, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        # stdout, not print: uvicorn captures the process stream.
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    # httpx logs request URLs at INFO; LiteLLM logs every completion verbosely.
    # Both can carry identifiers or prompt text, so only warnings pass.
    for noisy in ("httpx", "httpcore", "litellm", "LiteLLM"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Session ids travel in the URL path, so uvicorn's access log would record
    # them. They are not credentials, but a log should not accumulate a student's
    # conversation handles either.
    install_redacting_filter()


class _RedactSessionPaths(logging.Filter):
    """Mask `/chat/session/<id>` in any log record, including access logs.

    Arguments are masked in place and kept, because uvicorn's access formatter
    reads them itself (`record.args[1:5]`); replacing them with `()` raises inside
    the formatter and the record is dropped with a logging error.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                _mask_paths(arg) if isinstance(arg, str) else arg for arg in record.args
            )
        elif isinstance(record.args, dict):
            record.args = {
                key: _mask_paths(value) if isinstance(value, str) else value
                for key, value in record.args.items()
            }
        if isinstance(record.msg, str):
            record.msg = _mask_paths(record.msg)
        return True


def _mask_paths(value: str) -> str:
    return _SESSION_PATH_RE.sub(r"\1<sessions>/***", value)


def install_redacting_filter() -> None:
    """Attach the filter to every existing logger and the root."""
    log_filter = _RedactSessionPaths()
    loggers = [logging.getLogger()] + [
        logging.getLogger(name)
        for name in ("uvicorn", "uvicorn.access", "uvicorn.error")
    ]
    for logger in loggers:
        if not any(isinstance(f, _RedactSessionPaths) for f in logger.filters):
            logger.addFilter(log_filter)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger


__all__ = [
    "LOGGER",
    "bind_contextvars",
    "clear_contextvars",
    "configure_logging",
    "get_logger",
]
