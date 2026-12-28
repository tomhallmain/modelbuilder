"""Identifying and ending processes, including after a server restart."""

from __future__ import annotations

from typing import Optional

import psutil

# Creation times read at different moments can differ by rounding.
_CREATED_TOLERANCE_SECONDS = 1.0


def created_at(pid: int) -> Optional[float]:
    """Creation time of the process *pid*, or None when there is none."""
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def _find(pid: int, created: float) -> Optional[psutil.Process]:
    """The process *pid* if it is still the one created at *created*; PIDs are reused."""
    try:
        process = psutil.Process(pid)
        if abs(process.create_time() - created) > _CREATED_TOLERANCE_SECONDS:
            return None
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        return process
    except psutil.NoSuchProcess:
        return None
    except psutil.AccessDenied:
        # Processes started by this user are readable, so this is someone else's.
        return None


def is_alive(pid: int, created: float) -> bool:
    """Whether the process *pid* created at *created* is still running."""
    return _find(pid, created) is not None


def kill_tree(pid: int, created: float) -> None:
    """End that process and its descendants. A different process with the same PID is left alone."""
    process = _find(pid, created)
    if process is None:
        return
    try:
        victims = [process, *process.children(recursive=True)]
    except psutil.Error:
        victims = [process]
    for victim in victims:
        try:
            victim.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(victims, timeout=5)
