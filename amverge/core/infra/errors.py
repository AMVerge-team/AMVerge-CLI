from __future__ import annotations

"""structured error formatting, source-origin tracing, and cli boundaries."""

import sys
import threading
import traceback
from pathlib import Path
from typing import Any

_err_lock = threading.Lock()
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def format_error_origin(exc: BaseException) -> str:
    """return innermost `amverge/...` file:line in func for an exception."""
    tb = exc.__traceback__
    if tb is None:
        return "unknown"

    frames = traceback.extract_tb(tb)
    if not frames:
        return "unknown"

    chosen = frames[-1]
    for frame in reversed(frames):
        try:
            rel = Path(frame.filename).resolve().relative_to(_PACKAGE_ROOT)
            return f"amverge/{rel.as_posix()}:{frame.lineno} in {frame.name}"
        except ValueError:
            continue

    return f"{Path(chosen.filename).name}:{chosen.lineno} in {chosen.name}"


def format_scoped_error(
    scope: str,
    exc: BaseException,
    context: dict[str, Any] | None = None,
) -> str:
    """format a traceable error string with scope, source location, and cause."""
    origin = format_error_origin(exc)
    detail = str(exc).strip() or type(exc).__name__
    msg = f"[{scope} | {origin}] {type(exc).__name__}: {detail}"
    cause = exc.__cause__ or (
        exc.__context__ if not getattr(exc, "__suppress_context__", False) else None
    )
    if cause is not None:
        cause_detail = str(cause).strip() or type(cause).__name__
        msg = f"{msg} (caused by {type(cause).__name__}: {cause_detail})"
    if context:
        pairs = " ".join(f"{k}={v!r}" for k, v in context.items())
        msg = f"{msg} | {pairs}"
    return msg


def log_exception(
    scope: str,
    exc: BaseException,
    *,
    context: dict[str, Any] | None = None,
    include_traceback: bool = True,
    level: str = "ERROR",
) -> str:
    """write a structured, traceable error record to stderr."""
    formatted = format_scoped_error(scope, exc, context=context)
    tb_text = ""
    if include_traceback and exc.__traceback__ is not None:
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()

    with _err_lock:
        try:
            print(f"[{level}] {formatted}", file=sys.stderr, flush=True)
            if tb_text:
                print(tb_text, file=sys.stderr, flush=True)
        except (BrokenPipeError, ValueError, OSError):
            pass

    return formatted


def error_payload(
    scope: str,
    exc: BaseException,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """build a json-serializable error object preserving existing message/type keys."""
    payload: dict[str, Any] = {
        "message": str(exc).strip() or type(exc).__name__,
        "type": type(exc).__name__,
        "origin": format_error_origin(exc),
        "scope": scope,
    }
    if context:
        payload["context"] = context
    return payload


def user_error_message(
    action: str,
    exc: BaseException,
    hint: str | None = None,
) -> str:
    """build an informative user-facing error message with root cause and hint."""
    detail = str(exc).strip() or type(exc).__name__
    msg = f"{action}: {detail}"
    if hint:
        msg = f"{msg}\nHint: {hint}"
    return msg
