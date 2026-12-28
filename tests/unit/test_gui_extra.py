"""The desktop UI is optional: PySide6 is in the ``gui`` extra, and ``mb-gui`` says so."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

import ui.app as gui_app

_SETUP = Path(__file__).resolve().parents[2] / "setup.py"


def _requirements() -> tuple[list[str], dict[str, list[str]]]:
    """``install_requires`` and ``extras_require`` as written in setup.py."""
    for node in ast.walk(ast.parse(_SETUP.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "setup":
            values = {k.arg: k.value for k in node.keywords}
            return (
                ast.literal_eval(values["install_requires"]),
                ast.literal_eval(values["extras_require"]),
            )
    raise AssertionError("no setup() call found")


def test_only_the_extras_need_pyside6() -> None:
    core, extras = _requirements()
    assert not any("pyside6" in r.lower() for r in core)
    [requirement] = extras["gui"]
    assert requirement.lower().startswith("pyside6")
    assert requirement in extras["all"]


def test_missing_pyside6_names_the_extra(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("utils.config.enable_settings_printout", lambda: None)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", None)
    assert gui_app.main() == 1
    assert 'pip install -e ".[gui]"' in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != "win32", reason="mb-gui has no console on Windows only")
def test_missing_pyside6_without_console_opens_a_message_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    shown: list[str] = []
    monkeypatch.setattr(
        ctypes.windll.user32, "MessageBoxW", lambda _owner, text, *_rest: shown.append(text)
    )
    monkeypatch.setattr(sys, "stderr", None)
    gui_app._report_missing_qt(ImportError("no Qt"))
    monkeypatch.undo()
    assert len(shown) == 1
    assert ".[gui]" in shown[0] and "no Qt" in shown[0]
