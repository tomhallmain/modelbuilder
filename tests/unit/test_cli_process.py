"""Starting ``mb`` as a separate process."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mb import __version__
from mb.utils import cli_process
from mb.utils.cli_process import mb_cli_command, spawn_detached_cli


def test_command_runs_the_cli_module() -> None:
    assert mb_cli_command() == [sys.executable, "-m", "mb.cli"]


def test_compiled_build_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli_process, "IS_BUILD", True)
    log = tmp_path / "run.log"
    with pytest.raises(RuntimeError):
        spawn_detached_cli(["--version"], log_file=log)
    assert not log.exists()


def test_output_goes_to_the_log_file(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "run.log"
    proc = spawn_detached_cli(["--version"], log_file=log)
    assert proc.wait(timeout=120) == 0
    assert __version__ in log.read_text(encoding="utf-8")
