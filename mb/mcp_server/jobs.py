"""
Long-running commands as jobs that outlive the server.

Each job is a folder holding ``job.json`` (what to run, and the process running it), the log,
and the files of ``--job-dir``. State is derived from these files alone, so any server can
pick up the jobs of an earlier one. One job runs at a time, across all servers of a user.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from mb.mcp_server import processes
from mb.mcp_server.paths import PathPolicy, is_occupied
from mb.utils.app_paths import RESOURCE_ROOT
from mb.utils.cli_process import spawn_detached_cli
from mb.utils.command_output import ErrorCode
from mb.utils.job_dir import CANCEL_FILE, PROGRESS_FILE, RESULT_FILE, write_atomic
from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)

JOB_FILE = "job.json"
LOG_FILE = "job.log"
_LOCK_FILE = ".lock"

RETENTION_DAYS = 30
CANCEL_GRACE_SECONDS = 60.0
# The process renews its progress file every few seconds. The margin covers the imports
# before its first write.
_STALE_SECONDS = 120.0
_POLL_SECONDS = 1.0
_LOG_TAIL_BYTES = 256 * 1024
_LOG_LINE_CHARS = 2000


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LOST = "lost"
    """The process ended or stopped responding without leaving a result."""


FINAL_STATES = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED})


class UnknownJob(LookupError):
    """No job with that id is visible to this server."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(moment: datetime) -> str:
    return moment.isoformat(timespec="microseconds")


def _age(timestamp: str) -> float:
    """Seconds since an ISO *timestamp*."""
    return (_utc_now() - datetime.fromisoformat(timestamp)).total_seconds()


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """The object in *path*, or None when it is missing or unreadable."""
    for _attempt in range(20):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except PermissionError:
            # Windows can refuse a file that is just being replaced.
            time.sleep(0.02)
        except (OSError, ValueError):
            return None
    return None


class Job:
    """One job folder, read when the object is made."""

    def __init__(self, path: Path, data: Dict[str, Any]) -> None:
        self.path = path
        self.id = path.name
        self.data = data
        self.result = _read_json(path / RESULT_FILE)
        self.progress = _read_json(path / PROGRESS_FILE) or {}
        self.cancel_requested = (path / CANCEL_FILE).exists()
        self.state = self._derive_state()

    @property
    def error(self) -> Optional[Dict[str, str]]:
        if self.result is not None:
            return self.result.get("error")
        return self.data.get("start_error")

    def process_alive(self) -> bool:
        pid, created = self.data.get("pid"), self.data.get("process_created")
        return pid is not None and created is not None and processes.is_alive(pid, created)

    def _responding(self) -> bool:
        """Whether the process showed a sign of life recently, or was just started."""
        stamps = (self.data.get("started_at"), self.progress.get("updated_at"))
        try:
            return any(_age(s) < _STALE_SECONDS for s in stamps if s)
        except (TypeError, ValueError):
            return False

    def _derive_state(self) -> JobState:
        if self.result is None and self.data.get("start_error"):
            return JobState.FAILED
        if self.result is None and not self.data.get("started_at"):
            return JobState.CANCELLED if self.cancel_requested else JobState.QUEUED
        alive = False
        if self.result is None:
            # Without a recorded process (the server died while starting it) only the
            # signs of life are left to go by.
            known = self.data.get("process_created") is not None
            alive = self.process_alive() if known else self._responding()
            if not alive:
                # The result may have been written since it was first looked for.
                self.result = _read_json(self.path / RESULT_FILE)
        if self.result is not None:
            if self.result.get("ok"):
                return JobState.SUCCEEDED
            code = (self.result.get("error") or {}).get("code")
            return JobState.CANCELLED if code == ErrorCode.CANCELLED.value else JobState.FAILED
        if alive:
            return JobState.RUNNING if self._responding() else JobState.LOST
        return JobState.CANCELLED if self.cancel_requested else JobState.LOST

    def log_tail(self, lines: int) -> List[str]:
        """The last *lines* lines of the log."""
        try:
            with open(self.path / LOG_FILE, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(max(0, size - _LOG_TAIL_BYTES))
                text = f.read().decode("utf-8", errors="replace")
        except OSError:
            return []
        return [line[:_LOG_LINE_CHARS] for line in text.splitlines()[-lines:]]


class JobStore:
    """
    The jobs below *base*.

    Only jobs whose paths all lie within *policy* are visible, so a server cannot read
    results of one that was given other folders.
    """

    def __init__(self, base: Path, policy: PathPolicy, config_args: Sequence[str] = ()) -> None:
        self.base = Path(base)
        self.base.mkdir(parents=True, exist_ok=True)
        self._policy = policy
        self._config_args = list(config_args)
        self._children: Dict[str, subprocess.Popen] = {}
        self._create_lock = threading.Lock()
        self._last_created: Optional[datetime] = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # --- reading

    def _load(self, path: Path) -> Optional[Job]:
        try:
            valid = str(uuid.UUID(path.name)) == path.name
        except ValueError:
            return None
        data = _read_json(path / JOB_FILE) if valid else None
        return Job(path, data) if data is not None else None

    def _all(self) -> List[Job]:
        """Every job, oldest first."""
        found = (self._load(p) for p in self.base.iterdir() if p.is_dir() and not p.is_symlink())
        return sorted((j for j in found if j is not None), key=lambda j: j.data["created_at"])

    def _visible(self, job: Job) -> bool:
        return all(self._policy.contains(Path(p)) for p in job.data.get("paths", []))

    def list(self) -> List[Job]:
        """The visible jobs, newest first."""
        return [j for j in reversed(self._all()) if self._visible(j)]

    def get(self, job_id: str) -> Job:
        """Raises :class:`UnknownJob`."""
        try:
            name = str(uuid.UUID(job_id))
        except ValueError:
            raise UnknownJob(job_id) from None
        job = self._load(self.base / name)
        if job is None or not self._visible(job):
            raise UnknownJob(job_id)
        return job

    # --- changing

    def _next_created_at(self) -> str:
        """
        A creation time later than that of the job created before.

        Jobs run in the order of their creation times, and the clock can return the same time
        twice in a row (on Windows it can advance in steps of about 16 ms).
        """
        with self._create_lock:
            now = _utc_now()
            if self._last_created is not None and now <= self._last_created:
                now = self._last_created + timedelta(microseconds=1)
            self._last_created = now
        return _timestamp(now)

    def create(
        self,
        tool: str,
        arguments: Dict[str, Any],
        argv: Sequence[str],
        paths: Sequence[Path],
        *,
        keep: Sequence[Path] = (),
    ) -> Job:
        """
        Queue ``mb`` *argv*. *paths* are the resolved paths it uses.

        The job fails at its start if one of *keep* holds data by then, for instance written
        by a job that ran before it.
        """
        folder = self.base / str(uuid.uuid4())
        folder.mkdir()
        self._write(
            folder,
            {
                "schema": 1,
                "tool": tool,
                "arguments": arguments,
                "argv": [*self._config_args, *argv, "--job-dir", str(folder)],
                "paths": [str(p) for p in paths],
                "keep": [str(p) for p in keep],
                "created_at": self._next_created_at(),
            },
        )
        self._wake.set()
        return self.get(folder.name)

    def cancel(self, job_id: str) -> Job:
        """Ask a job to stop. A finished one stays as it is."""
        job = self.get(job_id)
        if job.state not in FINAL_STATES:
            (job.path / CANCEL_FILE).touch()
            self._wake.set()
            job = self.get(job_id)
        return job

    def remove_expired(self) -> None:
        """Delete the folders of jobs that ended more than ``RETENTION_DAYS`` ago."""
        with self._locked() as locked:
            if not locked:
                return
            for job in self._all():
                if job.state in (JobState.QUEUED, JobState.RUNNING) or job.process_alive():
                    continue
                last_change = max(p.stat().st_mtime for p in (job.path, *job.path.iterdir()))
                if time.time() - last_change > RETENTION_DAYS * 86400:
                    shutil.rmtree(job.path, ignore_errors=True)

    # --- scheduling

    def start(self) -> None:
        """Start queued jobs and enforce cancellations in the background."""
        self._thread = threading.Thread(target=self._run, name="mb-mcp-jobs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop scheduling. Running jobs go on; queued ones wait for the next server."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                self.tick()
            except Exception:
                logger.exception(_("Error while managing MCP jobs"))
            self._wake.wait(_POLL_SECONDS)

    def tick(self) -> None:
        """One scheduling step. Does nothing while another server is in the middle of one."""
        # poll() collects the exit status, without which a dead child stays a zombie on POSIX.
        self._children = {k: p for k, p in self._children.items() if p.poll() is None}
        with self._locked() as locked:
            if not locked:
                return
            busy = False
            queued: List[Job] = []
            for job in self._all():
                if job.state == JobState.QUEUED:
                    queued.append(job)
                elif job.state not in FINAL_STATES:
                    if job.cancel_requested and self._cancel_overdue(job):
                        logger.warning(
                            _("Job {id} did not react to cancellation; ending its process.").format(
                                id=job.id
                            )
                        )
                        processes.kill_tree(job.data["pid"], job.data["process_created"])
                    # A process that stopped responding still holds its memory.
                    busy = busy or job.state == JobState.RUNNING or job.process_alive()
            if queued and not busy:
                self._launch(queued[0])

    @staticmethod
    def _cancel_overdue(job: Job) -> bool:
        if not job.process_alive():
            return False
        try:
            requested = (job.path / CANCEL_FILE).stat().st_mtime
        except OSError:
            return False
        return time.time() - requested > CANCEL_GRACE_SECONDS

    def _launch(self, job: Job) -> None:
        for path in job.data.get("keep", []):
            if is_occupied(Path(path)):
                error = {"code": ErrorCode.INVALID_INPUT.value, "message": f"Already exists: {path}"}
                self._write(job.path, {**job.data, "start_error": error})
                return
        # Recorded first: should this server die now, no other one starts the job again.
        data = {**job.data, "started_at": _timestamp(_utc_now())}
        self._write(job.path, data)
        try:
            # The working directory is on the child's import path, so it must not be a
            # folder that holds user data.
            proc = spawn_detached_cli(
                data["argv"], log_file=job.path / LOG_FILE, cwd=RESOURCE_ROOT
            )
        except (OSError, RuntimeError) as e:
            logger.error(_("Could not start job {id}: {err}").format(id=job.id, err=e))
            data["start_error"] = {"code": ErrorCode.FAILED.value, "message": str(e)}
            self._write(job.path, data)
            return
        self._children[job.id] = proc
        data["pid"] = proc.pid
        # 0 matches no process: it ended before it could be looked at.
        data["process_created"] = processes.created_at(proc.pid) or 0.0
        self._write(job.path, data)
        logger.info(_("Started job {id} ({tool})").format(id=job.id, tool=data["tool"]))

    @staticmethod
    def _write(folder: Path, data: Dict[str, Any]) -> None:
        write_atomic(folder / JOB_FILE, json.dumps(data, indent=2), attempts=50)

    @contextmanager
    def _locked(self) -> Iterator[bool]:
        """Hold the lock shared by all servers; yields False when another one has it."""
        with open(self.base / _LOCK_FILE, "a+b") as f:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                if sys.platform == "win32":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
