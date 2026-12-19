from __future__ import annotations

from amverge.core.infra.errors import (
    error_payload,
    format_error_origin,
    format_scoped_error,
    user_error_message,
)


def _inner_failure() -> None:
    raise RuntimeError("boom inside helper")


def _outer_wrapper() -> None:
    try:
        _inner_failure()
    except RuntimeError as exc:
        raise ValueError("outer failure") from exc


def test_format_error_origin_and_scoped_error() -> None:
    try:
        _outer_wrapper()
    except ValueError as exc:
        origin = format_error_origin(exc)
        scoped = format_scoped_error("tests:test_error_handling", exc, context={"clip": 3})
        payload = error_payload("tests:test_error_handling", exc)
        user_msg = user_error_message("Export failed", exc, "Check file permissions.")

        assert "_outer_wrapper" in origin
        assert "test_error_handling" in scoped
        assert "ValueError: outer failure" in scoped
        assert "caused by RuntimeError: boom inside helper" in scoped
        assert "clip=3" in scoped
        assert payload["type"] == "ValueError"
        assert payload["message"] == "outer failure"
        assert payload["origin"] == origin
        assert "Export failed: outer failure" in user_msg
        assert "Hint: Check file permissions." in user_msg
