"""Starting ``mb`` commands as processes of their own."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

from mb.utils.app_paths import IS_BUILD
from mb.utils.translations import _


def mb_cli_command() -> List[str]:
    """
    The command line prefix that runs this installation's ``mb``.

    Raises:
        RuntimeError: In a compiled build, whose executable is not a Python interpreter.
    """
    if IS_BUILD:
        raise RuntimeError(
            _("Running mb commands in a separate process is not supported in the compiled build.")
        )
    return [sys.executable, "-m", "mb.cli"]


def spawn_detached_cli(args: Sequence[str], *, log_file: Path) -> subprocess.Popen:
    """
    Start ``mb`` with *args* in a process that outlives this one.

    Its stdout and stderr go to *log_file* as UTF-8; an existing file is overwritten.
    """
    cmd = [*mb_cli_command(), *args]
    popen_kw: dict = {
        "stdin": subprocess.DEVNULL,
        "stderr": subprocess.STDOUT,
        "env": {**os.environ, "PYTHONIOENCODING": "utf-8"},
    }
    if sys.platform == "win32":
        popen_kw["creationflags"] = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        popen_kw["start_new_session"] = True

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as log_f:
        return subprocess.Popen(cmd, stdout=log_f, **popen_kw)
