"""``--job-dir``: progress, cancellation and result of a command through a folder."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

import mb.cli as cli
from mb.cancellation import OperationCancelled, check_cancel_event
from mb.cli import create_parser, main
from mb.evaluate._contracts import MetricsRequest
from mb.evaluate._progress import report_images
from mb.models.types import ModelType
from mb.utils import job_dir as job_dir_module
from mb.utils.command_output import ErrorCode
from mb.utils.job_dir import (
    CANCEL_FILE,
    PROGRESS_FILE,
    RESULT_FILE,
    JobDir,
    job_cancel_event,
    job_progress,
)
from mb.utils.translations import _


@pytest.fixture(autouse=True)
def _fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(job_dir_module, "_POLL_SECONDS", 0.02)
    monkeypatch.setattr(job_dir_module, "_HEARTBEAT_SECONDS", 0.05)


def _read(path: Path) -> Dict[str, Any]:
    # Windows can refuse to open a file while it is being replaced.
    for _attempt in range(50):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            time.sleep(0.01)
    raise AssertionError(f"{path} stayed locked")


def _wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


@pytest.fixture
def fake_upscaler(monkeypatch: pytest.MonkeyPatch):
    """Replace the upscaler's work by a function that gets the cancel event."""

    def install(work: Callable[[threading.Event], bool]) -> None:
        class FakeUpscaler:
            def __init__(self, review_dir: Path) -> None:
                self.upscaled_dir = review_dir / "out"
                self.stats = {"total_found": {"a": 2}, "upscaled": {"a": 1}, "skipped": {"a": 1}}

            def run(self, *, cancel_event: threading.Event) -> bool:
                return work(cancel_event)

        monkeypatch.setattr(cli, "ImageUpscaler", FakeUpscaler)

    return install


def _upscale(tmp_path: Path, job: Path) -> int:
    return main(["data", "upscale", "--raw-data-dir", str(tmp_path), "--job-dir", str(job)])


@pytest.mark.parametrize(
    "argv",
    [
        ["data", "gather", "--source-dir", "s", "--subdirs", "a"],
        ["data", "convert"],
        ["data", "deduplicate"],
        ["data", "upscale"],
        ["data", "create-dataset"],
        ["train"],
        ["convert", "--input", "a", "--output", "b", "--target", "onnx"],
        ["evaluate", "metrics", "--model", "m", "--data-dir", "d"],
        ["evaluate", "misclassified", "--model", "m", "--data-dir", "d"],
        ["evaluate", "compare", "--model-a", "a", "--model-b", "b", "--data-dir", "d"],
        ["text", "evaluate", "--model", "m"],
        ["text", "score", "--model", "m", "--input", "i", "--output", "o"],
        ["export", "bundle", "--input", "i", "--output-dir", "o"],
    ],
)
def test_long_running_commands_have_the_option(argv: list[str]) -> None:
    args = create_parser().parse_args([*argv, "--job-dir", "job"])
    assert args.job_dir == Path("job")


def test_result_and_progress_are_written(tmp_path: Path, fake_upscaler) -> None:
    def work(cancel_event: threading.Event) -> bool:
        assert cancel_event is job_cancel_event()
        job_progress()("half", 0.5)
        return True

    fake_upscaler(work)
    job = tmp_path / "job"
    assert _upscale(tmp_path, job) == 0

    envelope = _read(job / RESULT_FILE)
    assert envelope["ok"] is True
    assert envelope["command"] == "data upscale"
    assert envelope["result"]["upscaled"] == {"a": 1}
    progress = _read(job / PROGRESS_FILE)
    assert (progress["message"], progress["fraction"]) == ("half", 0.5)
    assert not list(job.glob("*.tmp"))
    assert job_cancel_event() is None and job_progress() is None


def test_cancel_file_stops_a_running_command(tmp_path: Path, fake_upscaler) -> None:
    job = tmp_path / "job"

    def work(cancel_event: threading.Event) -> bool:
        (job / CANCEL_FILE).touch()
        assert cancel_event.wait(10)
        check_cancel_event(cancel_event)
        return True

    fake_upscaler(work)
    assert _upscale(tmp_path, job) == 130
    envelope = _read(job / RESULT_FILE)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == ErrorCode.CANCELLED.value


def test_cancel_file_present_at_start_prevents_the_work(tmp_path: Path, fake_upscaler) -> None:
    def work(_cancel_event: threading.Event) -> bool:
        raise AssertionError("must not run")

    fake_upscaler(work)
    job = tmp_path / "job"
    job.mkdir()
    (job / CANCEL_FILE).touch()
    assert _upscale(tmp_path, job) == 130


def test_errors_are_written(tmp_path: Path) -> None:
    job = tmp_path / "job"
    missing = tmp_path / "missing.pth"
    argv = ["convert", "--input", str(missing), "--output", "b", "--target", "onnx"]
    assert main([*argv, "--job-dir", str(job)]) == 1
    error = _read(job / RESULT_FILE)["error"]
    assert error["code"] == ErrorCode.NOT_FOUND.value
    assert error["message"] == _("Input model file not found: {path}").format(path=missing)


def test_folder_of_an_earlier_run_is_refused(tmp_path: Path, fake_upscaler) -> None:
    fake_upscaler(lambda _cancel_event: True)
    job = tmp_path / "job"
    assert _upscale(tmp_path, job) == 0
    before = (job / RESULT_FILE).read_bytes()
    fake_upscaler(lambda _cancel_event: pytest.fail("must not run"))
    assert _upscale(tmp_path, job) == 1
    assert (job / RESULT_FILE).read_bytes() == before


def test_timestamp_is_renewed_without_progress(tmp_path: Path) -> None:
    job = JobDir(tmp_path)
    job.open()
    try:
        first = _read(tmp_path / PROGRESS_FILE)["updated_at"]
        _wait_for(lambda: _read(tmp_path / PROGRESS_FILE)["updated_at"] != first)
    finally:
        job.close()


@pytest.mark.parametrize("given, stored", [(None, None), (float("nan"), None), (1.5, 1.0)])
def test_fraction_is_none_or_within_bounds(tmp_path: Path, given: Any, stored: Any) -> None:
    job = JobDir(tmp_path)
    job.open()
    job.report("x", given)
    job.close()
    assert _read(tmp_path / PROGRESS_FILE)["fraction"] == stored


def test_evaluation_reports_and_stops(tmp_path: Path) -> None:
    seen: list = []
    event = threading.Event()
    req = MetricsRequest(
        model_path=tmp_path / "m.pth",
        data_dir=tmp_path,
        model_type=ModelType.IMAGE_CLASSIFICATION,
        cancel_event=event,
        progress=lambda message, fraction: seen.append((message, fraction)),
    )
    report_images(req, 1, 4)
    assert seen == [(_("Evaluated {n} of {total} images").format(n=1, total=4), 0.25)]
    event.set()
    with pytest.raises(OperationCancelled):
        report_images(req, 2, 4)
    assert len(seen) == 1
