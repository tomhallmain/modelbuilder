"""
Results and errors of CLI commands, as text or as one JSON document (``--json``).

Handlers report through :func:`show_result` and :func:`fail`. Inside
:func:`capture_command_output` these are collected for the JSON envelope; elsewhere the
result's text is printed. Errors are logged in both cases.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from contextlib import contextmanager, redirect_stdout
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional

from mb.cancellation import OperationCancelled
from mb.utils.torch_loading import UnsafeTorchFileError
from mb.utils.translations import _

JSON_SCHEMA_VERSION = 1


class ErrorCode(str, Enum):
    """Fixed identifiers for ``error.code``; part of the JSON format, never translated."""

    NOT_FOUND = "not_found"
    INVALID_INPUT = "invalid_input"
    UNSAFE_FILE = "unsafe_file"
    MISSING_DEPENDENCY = "missing_dependency"
    NOT_IMPLEMENTED = "not_implemented"
    CANCELLED = "cancelled"
    FAILED = "failed"


def error_code_for(exc: BaseException) -> ErrorCode:
    """The code describing *exc*; :attr:`ErrorCode.FAILED` when nothing more specific fits."""
    if isinstance(exc, (KeyboardInterrupt, OperationCancelled)):
        return ErrorCode.CANCELLED
    if isinstance(exc, UnsafeTorchFileError):
        return ErrorCode.UNSAFE_FILE
    if isinstance(exc, FileNotFoundError):
        return ErrorCode.NOT_FOUND
    if isinstance(exc, ImportError) or isinstance(exc.__cause__, ImportError):
        return ErrorCode.MISSING_DEPENDENCY
    if isinstance(exc, NotImplementedError):
        return ErrorCode.NOT_IMPLEMENTED
    if isinstance(exc, ValueError):
        return ErrorCode.INVALID_INPUT
    return ErrorCode.FAILED


def to_json_value(value: Any) -> Any:
    """
    *value* reduced to what JSON can express; NaN and infinities become ``None``.

    Raises:
        TypeError: *value* contains an object without a JSON counterpart.
    """
    if isinstance(value, Enum):
        return to_json_value(value.value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_value(v) for v in value]
    if hasattr(value, "tolist"):  # numpy scalars and arrays
        return to_json_value(value.tolist())
    raise TypeError(f"no JSON form for {type(value).__name__}")


class CommandOutput:
    """What one command reported."""

    def __init__(self) -> None:
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[Dict[str, str]] = None

    def to_json(self, command: str, exit_code: int) -> str:
        """
        The envelope as one line of ASCII JSON, readable whatever encoding stdout uses.

        ``ok`` says whether the command delivered a result. A result can still be negative
        (a failed check, too little space); the exit code is non-zero then.
        """
        error = self.error
        if error is None and self.result is None and exit_code != 0:
            error = {
                "code": ErrorCode.FAILED.value,
                "message": _("The command failed with exit code {code}.").format(code=exit_code),
            }
        envelope: Dict[str, Any] = {
            "schema": JSON_SCHEMA_VERSION,
            "command": command,
            "ok": error is None,
        }
        if error is None:
            envelope["result"] = self.result
        else:
            envelope["error"] = error
        return json.dumps(envelope, ensure_ascii=True, allow_nan=False)


_current: ContextVar[Optional[CommandOutput]] = ContextVar("mb_command_output", default=None)


@contextmanager
def capture_command_output() -> Iterator[CommandOutput]:
    """Collect results and errors within this block and send other prints to stderr."""
    output = CommandOutput()
    token = _current.set(output)
    try:
        with redirect_stdout(sys.stderr):
            yield output
    finally:
        _current.reset(token)


def show_result(data: Mapping[str, Any], text: Optional[str] = None) -> None:
    """Report a command's result: *data* for JSON, *text* (if any) for the terminal."""
    output = _current.get()
    if output is not None:
        output.result = to_json_value(data)
    elif text is not None:
        print(text)


def record_error(message: str, code: ErrorCode) -> None:
    """Report an error for JSON without logging it."""
    output = _current.get()
    if output is not None:
        output.error = {"code": code.value, "message": message}


def fail(
    logger: logging.Logger,
    message: str,
    *,
    code: ErrorCode = ErrorCode.FAILED,
    exc: Optional[BaseException] = None,
    exc_info: bool = False,
) -> int:
    """Log and report an error, taking its code from *exc* if given. Returns exit code 1."""
    logger.error(message, exc_info=exc_info)
    record_error(message, error_code_for(exc) if exc is not None else code)
    return 1
