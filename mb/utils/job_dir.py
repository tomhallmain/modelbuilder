"""
Progress, cancellation and result of a running command, exchanged through a folder.

``--job-dir`` lets another process follow a command without sharing a console or a parent:

- ``progress.json`` holds the latest message and fraction. Its timestamp is renewed while
  the process lives, even without progress.
- Creating a file named ``cancel`` sets the command's cancel event.
- ``result.json`` holds the result envelope and is written last.

Files are replaced atomically, so a reader never sees a partial one.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)

PROGRESS_FILE = "progress.json"
CANCEL_FILE = "cancel"
RESULT_FILE = "result.json"

ProgressFn = Callable[[str, Optional[float]], None]

# How often the folder is checked for a cancel request; also the shortest gap between two
# writes of the progress file.
_POLL_SECONDS = 1.0
_HEARTBEAT_SECONDS = 5.0
_REPLACE_RETRY_SECONDS = 0.1


def _write_atomic(path: Path, text: str, *, attempts: int) -> None:
    """Replace *path* with *text*. Windows refuses while a reader has it open, hence retries."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(1, attempts + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(_REPLACE_RETRY_SECONDS)


class JobDir:
    """The folder of one command run; :meth:`open` and :meth:`close` bracket the command."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._message = _("Running…")
        self._fraction: Optional[float] = None
        self._changed = True
        self._last_write = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._token: Optional[Token] = None

    def open(self) -> None:
        """
        Start reporting and make this the current job. A cancel file that is already there
        counts, so a job can be cancelled before its process is up.

        Raises:
            OSError: The folder is not writable or belongs to an earlier run.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        for name in (PROGRESS_FILE, RESULT_FILE):
            if (self.path / name).exists():
                raise FileExistsError(
                    _("it already contains {name} from another run").format(name=name)
                )
        self._write_progress(attempts=1)
        self._check_cancel()
        self._thread = threading.Thread(target=self._watch, name="mb-job-dir", daemon=True)
        self._thread.start()
        self._token = _current.set(self)

    def close(self) -> None:
        """Stop reporting, leaving the last progress on disk."""
        if self._token is not None:
            _current.reset(self._token)
            self._token = None
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._try_write_progress()

    def report(self, message: str, fraction: Optional[float] = None) -> None:
        """Note the latest progress; *fraction* is in ``[0, 1]`` or None when unknown."""
        if fraction is not None:
            fraction = min(max(float(fraction), 0.0), 1.0) if math.isfinite(fraction) else None
        with self._lock:
            self._message = str(message)
            self._fraction = fraction
            self._changed = True

    def write_result(self, envelope: str) -> None:
        """Write the result envelope. Raises ``OSError`` when that is not possible."""
        _write_atomic(self.path / RESULT_FILE, envelope + "\n", attempts=50)

    def _check_cancel(self) -> None:
        if (self.path / CANCEL_FILE).exists():
            self.cancel_event.set()

    def _write_progress(self, *, attempts: int) -> None:
        with self._lock:
            data = {
                "schema": 1,
                "pid": os.getpid(),
                "message": self._message,
                "fraction": self._fraction,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            }
            self._changed = False
        _write_atomic(self.path / PROGRESS_FILE, json.dumps(data), attempts=attempts)
        self._last_write = time.monotonic()

    def _try_write_progress(self) -> None:
        try:
            self._write_progress(attempts=5)
        except OSError as e:
            # Progress is informative only; the command itself goes on.
            logger.debug("Could not write %s: %s", self.path / PROGRESS_FILE, e)

    def _watch(self) -> None:
        while not self._stop.wait(_POLL_SECONDS):
            self._check_cancel()
            if self._changed or time.monotonic() - self._last_write >= _HEARTBEAT_SECONDS:
                self._try_write_progress()


_current: ContextVar[Optional[JobDir]] = ContextVar("mb_job_dir", default=None)


def job_cancel_event() -> Optional[threading.Event]:
    """The cancel event of the current ``--job-dir`` run, or None without one."""
    job = _current.get()
    return job.cancel_event if job is not None else None


def job_progress() -> Optional[ProgressFn]:
    """The progress callback of the current ``--job-dir`` run, or None without one."""
    job = _current.get()
    return job.report if job is not None else None
