"""Short ``mb`` commands, run to completion for one tool call."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Sequence

import anyio
import anyio.to_thread

from mb.mcp_server import processes
from mb.utils.app_paths import RESOURCE_ROOT
from mb.utils.cli_process import mb_cli_command

_MAX_PARALLEL = 4
_ERROR_LOG_CHARS = 2000


class CommandFailed(Exception):
    """The command delivered no result; the message is meant for the client."""


class CommandRunner:
    """Runs ``mb`` with *config_args* and ``--json``."""

    def __init__(self, config_args: Sequence[str] = ()) -> None:
        self._config_args = list(config_args)
        self._slots = anyio.Semaphore(_MAX_PARALLEL)

    async def run(self, argv: Sequence[str]) -> Dict[str, Any]:
        """
        The command's result. Its process ends when the call is cancelled.

        Raises:
            CommandFailed: The command reported an error or died.
        """
        async with self._slots:
            proc = self._start([*mb_cli_command(), *self._config_args, *argv, "--json"])
            created = processes.created_at(proc.pid)
            try:
                stdout, stderr = await anyio.to_thread.run_sync(
                    proc.communicate, abandon_on_cancel=True
                )
            except BaseException:
                # The abandoned thread is still in communicate(), which returns after this.
                if created is not None:
                    processes.kill_tree(proc.pid, created)
                raise
        return self._result(proc.returncode, stdout, stderr)

    @staticmethod
    def _start(cmd: List[str]) -> subprocess.Popen:
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # On the child's import path, so not a folder that holds user data.
            cwd=RESOURCE_ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )

    @staticmethod
    def _result(returncode: int, stdout: bytes, stderr: bytes) -> Dict[str, Any]:
        try:
            envelope = json.loads(stdout)
        except ValueError:
            log = stderr.decode("utf-8", errors="replace").strip()[-_ERROR_LOG_CHARS:]
            raise CommandFailed(f"mb exited with code {returncode} and no result. {log}") from None
        if not envelope["ok"]:
            error = envelope["error"]
            raise CommandFailed(f"{error['code']}: {error['message']}")
        return envelope["result"] or {}
