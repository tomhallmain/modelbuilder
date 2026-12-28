"""Same-drive confirmation of ``mb data create-dataset`` with and without a terminal."""

from __future__ import annotations

import builtins
import io
import logging
import sys
from pathlib import Path

import pytest

from mb.cli import create_parser
from mb.data.dataset import confirm_user_action

logger = logging.getLogger("test_create_dataset_confirmation")


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _platform_that_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows skips the question on the system drive."""
    monkeypatch.setattr("platform.system", lambda: "Linux")


def _args(tmp_path: Path, *extra: str):
    return create_parser().parse_args(
        ["data", "create-dataset", "--raw-data-dir", str(tmp_path / "raw"), *extra]
    )


def _no_input(_prompt: str = "") -> str:
    raise AssertionError("input() must not be called")


@pytest.mark.parametrize("stdin", [None, io.StringIO("y\n")])
def test_refuses_without_terminal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stdin) -> None:
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(builtins, "input", _no_input)
    assert confirm_user_action(logger, _args(tmp_path)) is False


@pytest.mark.parametrize("flag", ["--yes", "-y"])
def test_yes_confirms_without_asking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str
) -> None:
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(builtins, "input", _no_input)
    assert confirm_user_action(logger, _args(tmp_path, flag)) is True


@pytest.mark.parametrize("answer, expected", [("y", True), ("", False), ("n", False)])
def test_terminal_is_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: str, expected: bool
) -> None:
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr(builtins, "input", lambda _prompt="": answer)
    assert confirm_user_action(logger, _args(tmp_path)) is expected
