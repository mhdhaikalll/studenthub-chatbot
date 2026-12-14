"""Production log hygiene.

Access logs are written by uvicorn, not by structlog, so they bypass the redaction
processor entirely. Session ids ride in the URL path and would otherwise be recorded
for every reload and delete.

These tests exercise the filter itself, because capturing through `caplog` depends on
logger propagation settings that uvicorn changes.
"""

from __future__ import annotations

import logging

from app.obs.logging import _RedactSessionPaths, configure_logging


def _record(msg: str, args: tuple[object, ...]) -> logging.LogRecord:
    return logging.LogRecord(
        "uvicorn.access", logging.INFO, __file__, 1, msg, args, None
    )


def test_session_ids_are_masked_in_access_log_args() -> None:
    record = _record(
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", "/chat/session/RT-xDR0E37xjny16xagEBpDx", "1.1", 200),
    )
    result = _RedactSessionPaths().filter(record)
    rendered = record.getMessage()
    assert result is True
    assert "RT-xDR0E37xjny16xagEBpDx" not in rendered
    assert "/chat/session/" in rendered
    # uvicorn's access formatter reads record.args[1:5] itself, so the arguments
    # must survive: emptying them made the formatter raise and drop the record.
    assert isinstance(record.args, tuple)
    assert len(record.args) == 5
    assert record.args[4] == 200


def test_session_ids_are_masked_in_a_plain_message() -> None:
    record = _record("DELETE /chat/session/abcDEF123456 succeeded", ())
    _RedactSessionPaths().filter(record)
    assert "abcDEF123456" not in record.getMessage()


def test_other_paths_are_untouched() -> None:
    record = _record('"%s %s" %d', ("POST", "/chat", 200))
    _RedactSessionPaths().filter(record)
    assert record.getMessage() == '"POST /chat" 200'


def test_non_string_args_survive() -> None:
    record = _record("%s %d", ("/chat", 42))
    _RedactSessionPaths().filter(record)
    assert record.getMessage() == "/chat 42"


def test_filter_is_installed_on_the_access_logger() -> None:
    configure_logging("INFO")
    access = logging.getLogger("uvicorn.access")
    names = [type(f).__name__ for f in access.filters]
    assert "._RedactSessionPaths" in names or "_RedactSessionPaths" in names


def test_filter_is_not_installed_twice() -> None:
    configure_logging("INFO")
    configure_logging("INFO")
    access = logging.getLogger("uvicorn.access")
    names = [type(f).__name__ for f in access.filters]
    assert names.count("_RedactSessionPaths") == 1
