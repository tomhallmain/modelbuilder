"""Background jobs of the MCP server, with a small script standing in for ``mb``."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import pytest

pytest.importorskip("psutil")

from mb.mcp_server import jobs as jobs_module
from mb.mcp_server import processes
from mb.mcp_server.jobs import JOB_FILE, LOG_FILE, Job, JobState, JobStore, UnknownJob
from mb.mcp_server.paths import PathPolicy
from mb.utils import cli_process
from mb.utils.job_dir import CANCEL_FILE, RESULT_FILE

# Usage: MODE --job-dir DIR
_FAKE_MB = """
import datetime, json, os, sys, time
mode, folder = sys.argv[1], sys.argv[3]

def write(name, data):
    with open(os.path.join(folder, name + ".x"), "w") as f:
        json.dump(data, f)
    os.replace(os.path.join(folder, name + ".x"), os.path.join(folder, name))

now = datetime.datetime.now(datetime.timezone.utc).isoformat()
write("progress.json", {"message": "working", "fraction": 0.5, "updated_at": now})
print("hello from", mode, flush=True)
if mode == "ok":
    write("result.json", {"ok": True, "result": {"n": 1}})
elif mode == "fail":
    write("result.json", {"ok": False, "error": {"code": "failed", "message": "no"}})
    sys.exit(1)
elif mode == "wait":
    while not os.path.exists(os.path.join(folder, "cancel")):
        time.sleep(0.02)
    write("result.json", {"ok": False, "error": {"code": "cancelled", "message": "stop"}})
    sys.exit(130)
elif mode == "hang":
    time.sleep(120)
"""


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = tmp_path / "fake_mb.py"
    script.write_text(_FAKE_MB, encoding="utf-8")
    monkeypatch.setattr(cli_process, "mb_cli_command", lambda: [sys.executable, str(script)])
    made = JobStore(tmp_path / "jobs", PathPolicy([tmp_path]))
    yield made
    for job in made.list():
        if job.data.get("pid"):
            processes.kill_tree(job.data["pid"], job.data["process_created"])


def _create(store: JobStore, mode: str) -> str:
    return store.create("tool", {"mode": mode}, [mode], [store.base]).id


def _tick_until(store: JobStore, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        store.tick()
        time.sleep(0.02)


def _tick_until_state(store: JobStore, job_id: str, state: JobState) -> Job:
    _tick_until(store, lambda: store.get(job_id).state == state)
    return store.get(job_id)


def test_successful_job(store: JobStore) -> None:
    job_id = _create(store, "ok")
    assert store.get(job_id).state == JobState.QUEUED
    job = _tick_until_state(store, job_id, JobState.SUCCEEDED)
    assert job.result["result"] == {"n": 1}
    assert job.progress["fraction"] == 0.5
    assert job.log_tail(10) == ["hello from ok"]


def test_failed_job(store: JobStore) -> None:
    job = _tick_until_state(store, _create(store, "fail"), JobState.FAILED)
    assert job.error == {"code": "failed", "message": "no"}


def test_job_that_cannot_start(store: JobStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_process, "mb_cli_command", lambda: [str(store.base / "missing")])
    assert _tick_until_state(store, _create(store, "ok"), JobState.FAILED).error


def test_process_that_ends_without_result_is_lost(store: JobStore) -> None:
    _tick_until_state(store, _create(store, "crash"), JobState.LOST)


def test_one_job_at_a_time_in_order(store: JobStore) -> None:
    first, second = _create(store, "wait"), _create(store, "ok")
    _tick_until_state(store, first, JobState.RUNNING)
    store.tick()
    assert store.get(second).state == JobState.QUEUED
    store.cancel(first)
    _tick_until_state(store, first, JobState.CANCELLED)
    _tick_until_state(store, second, JobState.SUCCEEDED)


def test_jobs_created_at_the_same_clock_time_keep_their_order(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = jobs_module._utc_now()
    monkeypatch.setattr(jobs_module, "_utc_now", lambda: now)
    created = [_create(store, "ok") for _ in range(8)]
    assert [j.id for j in reversed(store.list())] == created


def test_job_does_not_start_over_output_written_meanwhile(store: JobStore, tmp_path: Path) -> None:
    output, empty = tmp_path / "out.onnx", tmp_path / "empty"
    empty.mkdir()
    job = store.create("tool", {}, ["ok"], [output], keep=[output, empty])
    output.write_bytes(b"earlier job")
    failed = _tick_until_state(store, job.id, JobState.FAILED)
    assert str(output) in failed.error["message"]
    assert not (failed.path / LOG_FILE).exists()
    output.unlink()
    again = store.create("tool", {}, ["ok"], [output], keep=[output, empty])
    _tick_until_state(store, again.id, JobState.SUCCEEDED)


def test_queued_job_can_be_cancelled(store: JobStore) -> None:
    job_id = _create(store, "ok")
    assert store.cancel(job_id).state == JobState.CANCELLED
    store.tick()
    assert not (store.base / job_id / LOG_FILE).exists()


def test_finished_job_is_not_cancelled(store: JobStore) -> None:
    job_id = _create(store, "ok")
    _tick_until_state(store, job_id, JobState.SUCCEEDED)
    assert store.cancel(job_id).state == JobState.SUCCEEDED
    assert not (store.base / job_id / CANCEL_FILE).exists()


def test_unresponsive_job_is_ended(store: JobStore, monkeypatch: pytest.MonkeyPatch) -> None:
    job_id = _create(store, "hang")
    job = _tick_until_state(store, job_id, JobState.RUNNING)
    _tick_until(store, lambda: store.get(job_id).process_alive())
    monkeypatch.setattr(jobs_module, "CANCEL_GRACE_SECONDS", -1.0)
    store.cancel(job_id)
    job = _tick_until_state(store, job_id, JobState.CANCELLED)
    assert not job.process_alive()


def test_silent_job_is_lost_but_keeps_its_slot(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _create(store, "hang"), _create(store, "ok")
    _tick_until_state(store, first, JobState.RUNNING)
    monkeypatch.setattr(jobs_module, "_STALE_SECONDS", 0.0)
    assert store.get(first).state == JobState.LOST
    store.tick()
    assert store.get(second).state == JobState.QUEUED


def test_another_server_finds_the_job(store: JobStore, tmp_path: Path) -> None:
    job_id = _create(store, "wait")
    _tick_until_state(store, job_id, JobState.RUNNING)
    later = JobStore(store.base, PathPolicy([tmp_path]))
    assert later.get(job_id).state == JobState.RUNNING
    later.cancel(job_id)
    _tick_until_state(later, job_id, JobState.CANCELLED)


def test_jobs_of_other_folders_are_hidden(store: JobStore, tmp_path: Path) -> None:
    job_id = _create(store, "ok")
    other = tmp_path / "other"
    other.mkdir()
    narrow = JobStore(store.base, PathPolicy([other]))
    assert narrow.list() == []
    with pytest.raises(UnknownJob):
        narrow.get(job_id)


@pytest.mark.parametrize("job_id", ["", "..", "../jobs", "00000000-0000-4000-8000-000000000000"])
def test_unknown_ids(store: JobStore, job_id: str) -> None:
    with pytest.raises(UnknownJob):
        store.get(job_id)


def test_scheduling_waits_for_the_lock(store: JobStore) -> None:
    job_id = _create(store, "ok")
    with JobStore(store.base, store._policy)._locked() as locked:
        assert locked
        store.tick()
        assert store.get(job_id).state == JobState.QUEUED
    _tick_until_state(store, job_id, JobState.SUCCEEDED)


def test_only_old_finished_jobs_are_removed(store: JobStore) -> None:
    old, recent = _create(store, "ok"), _create(store, "ok")
    for job_id in (old, recent):
        _tick_until_state(store, job_id, JobState.SUCCEEDED)
    queued = _create(store, "ok")
    long_ago = time.time() - (jobs_module.RETENTION_DAYS + 1) * 86400
    for job_id in (old, queued):
        folder = store.base / job_id
        for path in (*folder.iterdir(), folder):
            os.utime(path, (long_ago, long_ago))
    store.remove_expired()
    assert {j.id for j in store.list()} == {recent, queued}
    assert (store.base / recent / RESULT_FILE).exists()


def test_other_process_with_the_same_pid_is_left_alone() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        created = processes.created_at(proc.pid)
        assert processes.is_alive(proc.pid, created)
        assert not processes.is_alive(proc.pid, created - 100)
        processes.kill_tree(proc.pid, created - 100)
        assert proc.poll() is None
        processes.kill_tree(proc.pid, created)
        assert not processes.is_alive(proc.pid, created)
    finally:
        proc.kill()
        proc.wait(timeout=10)


def test_unreadable_job_file_is_ignored(store: JobStore) -> None:
    job_id = _create(store, "ok")
    (store.base / job_id / JOB_FILE).write_text("{", encoding="utf-8")
    assert store.list() == []
    store.tick()
