"""Redaction: tokens, cookies, API keys and PII never reach a log line."""

from __future__ import annotations

import json

import structlog

from app.guard.redact import REDACTED, redacting_processor, scrub, scrub_value
from app.obs.logging import configure_logging

JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    ".eyJzdWIiOiIzZjFjMmI0YS01ZDZlLTRmNzAtOGE5Yi0wYzFkMmUzZjRhNWIiLCJ2ZXIiOjF9"
    ".c2lnbmF0dXJlLXZhbHVlLXRoYXQtaXMtbG9uZy1lbm91Z2g"
)


def test_authorization_header_redacted() -> None:
    cleaned = scrub({"Authorization": f"Bearer {JWT}"})
    assert cleaned == {"Authorization": REDACTED}


def test_nested_and_list_values_redacted() -> None:
    record = {
        "headers": {"Cookie": "sid=abc", "accept": "text/event-stream"},
        "users": [{"email": "ali@student.uitm.edu.my", "name": "Ali"}],
        "api_key": "sk-live-123",
    }
    cleaned = scrub(record)
    assert cleaned["headers"]["Cookie"] == REDACTED
    assert cleaned["headers"]["accept"] == "text/event-stream"
    assert cleaned["users"][0]["email"] == REDACTED
    assert cleaned["users"][0]["name"] == "Ali"
    assert cleaned["api_key"] == REDACTED


def test_student_id_redacted() -> None:
    assert scrub({"studentId": "2023123456", "program": "CS"}) == {
        "studentId": REDACTED,
        "program": "CS",
    }


def test_inline_bearer_and_jwt_in_free_text() -> None:
    assert JWT not in scrub_value(f"upstream said Bearer {JWT}")
    assert JWT not in scrub_value(f"token={JWT}")
    assert "ali@student.uitm.edu.my" not in scrub_value("user ali@student.uitm.edu.my")


def test_processor_scrubs_in_place_events() -> None:
    event = {"event": "turn", "Authorization": "Bearer x", "turn_id": "t-1"}
    out = redacting_processor(None, "info", event)
    assert out["Authorization"] == REDACTED
    assert out["turn_id"] == "t-1"
    assert out["event"] == "turn"


def test_rendered_json_log_contains_no_token(capsys) -> None:
    configure_logging("INFO", json_logs=True)
    logger = structlog.get_logger("test")
    logger.info("request", authorization=f"Bearer {JWT}", email="a@b.my")

    captured = capsys.readouterr()
    assert JWT not in captured.out
    assert "a@b.my" not in captured.out
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["authorization"] == REDACTED
    assert payload["level"] == "info"
