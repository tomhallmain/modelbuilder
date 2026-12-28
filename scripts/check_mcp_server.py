#!/usr/bin/env python3
"""
Check ``mb mcp`` end to end: a real server process, real jobs, a real training.

Without arguments the script makes a small image set in a temporary folder and goes through
every permission level: preparing the data with ``--allow-write``, training with
``--allow-train``, evaluating while the client disconnects and returns, converting, and
cancelling and resuming a training. Jobs and logs of the servers it starts go to the same
folder, so neither the user's data nor their jobs are touched. The first run downloads the
pretrained resnet18 weights if they are missing.

With ``--model`` and/or ``--dataset`` it runs the read-only checks on those instead, and
writes nothing beside them.

The script speaks MCP over the server's stdin and stdout itself. The MCP SDK's own client
would end running jobs together with the server on Windows, which is a property of that
client and would hide whether the server lets its jobs go on.

Needs ``pip install -e ".[mcp,pytorch]"``.

Usage:
  python scripts/check_mcp_server.py
  python scripts/check_mcp_server.py --keep
  python scripts/check_mcp_server.py --model D:/ml/m.pth --architecture resnet34 --dataset D:/ml/data
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mb.utils.translations import _  # noqa: E402

PROTOCOL_VERSION = "2025-06-18"

READ_TOOLS = {
    "info_model", "info_dataset", "estimate_space", "text_verify", "text_compare_runs",
    "evaluate_metrics", "evaluate_misclassified", "evaluate_compare",
    "job_status", "job_list", "job_log", "job_cancel",
}
WRITE_TOOLS = {
    "data_gather", "data_convert", "data_deduplicate", "data_upscale", "data_create_dataset",
    "convert_model", "export_bundle", "text_evaluate", "text_score",
}
TRAIN_TOOLS = {"train"}

ARCHITECTURE = "resnet18"
CLASSES = ("blue", "red")
IMAGES_PER_CLASS = 40
TEST_PER_CLASS = 8

ENDED = {"succeeded", "failed", "cancelled", "lost"}
CALL_TIMEOUT = 300.0
CLOSE_TIMEOUT = 20.0
#: The server ends a job that ignores a cancel request after a minute.
CANCEL_TIMEOUT = 120.0
EXIT_TIMEOUT = 30.0


class CheckAborted(Exception):
    """The remaining checks need something that did not work."""


class ToolRefused(Exception):
    """The server answered a tool call with an error."""


class Report:
    """Prints each check as it finishes and counts them."""

    def __init__(self) -> None:
        self.passed = 0
        self.skipped = 0
        self.failures: List[str] = []

    def section(self, title: str) -> None:
        print(f"\n{title}", flush=True)

    def note(self, text: str) -> None:
        print(f"         {text}", flush=True)

    def check(self, name: str, ok: bool, detail: Any = "") -> bool:
        if ok:
            self.passed += 1
            print(f"  [OK]   {name}", flush=True)
        else:
            self.failures.append(name)
            print(f"  [FAIL] {name}", flush=True)
            if detail not in ("", None):
                self.note(str(detail))
        return ok

    def require(self, name: str, ok: bool, detail: Any = "") -> None:
        """A check the following ones depend on."""
        if not self.check(name, ok, detail):
            raise CheckAborted(name)

    def skip(self, name: str, reason: str) -> None:
        self.skipped += 1
        print(f"  [SKIP] {name}", flush=True)
        self.note(reason)


class Server:
    """``mb mcp`` as a child process, and the client's side of the protocol."""

    def __init__(self, work: Path, roots: Sequence[Path], *options: str) -> None:
        self._log_path = work / "server.log"
        self._log = open(self._log_path, "ab")
        self._answers: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._last_id = 0
        command = [sys.executable, "-m", "mb.cli", "mcp"]
        for root in roots:
            command += ["--root", str(root)]
        self.process = subprocess.Popen(
            [*command, *options],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            cwd=REPO_ROOT,
            env=server_environment(work),
        )
        threading.Thread(target=self._read, daemon=True).start()

    def __enter__(self) -> "Server":
        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "check_mcp_server", "version": "1"},
                },
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> bool:
        """Disconnect as a client does. Returns whether the server then ended by itself."""
        by_itself = True
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            by_itself = False
            self.process.kill()
            self.process.wait()
        self._log.close()
        return by_itself

    def _read(self) -> None:
        for line in self.process.stdout:
            self._answers.put(line)
        self._answers.put(None)

    def _send(self, message: Dict[str, Any]) -> None:
        try:
            self.process.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except OSError as e:
            raise self._ended() from e

    def _ended(self) -> CheckAborted:
        tail = self._log_path.read_text(encoding="utf-8", errors="replace").strip()[-1500:]
        return CheckAborted(_("The server ended unexpectedly. Its log:") + f"\n{tail}")

    def _request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        self._last_id += 1
        self._send({"jsonrpc": "2.0", "id": self._last_id, "method": method, "params": params})
        deadline = time.monotonic() + CALL_TIMEOUT
        while True:
            try:
                line = self._answers.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise CheckAborted(
                    _("No answer to {method} within {n:.0f} s").format(method=method, n=CALL_TIMEOUT)
                ) from None
            if line is None:
                raise self._ended()
            try:
                message = json.loads(line)
            except ValueError:
                raise CheckAborted(
                    _("The server wrote something other than MCP to stdout: {line}").format(
                        line=line[:200]
                    )
                ) from None
            if message.get("id") != self._last_id or "method" in message:
                continue
            if "error" in message:
                raise ToolRefused(message["error"].get("message", ""))
            return message["result"]

    def tools(self) -> Set[str]:
        return {tool["name"] for tool in self._request("tools/list", {})["tools"]}

    def call(self, tool: str, **arguments: Any) -> Dict[str, Any]:
        """The structured result. Raises :class:`ToolRefused` for an error."""
        result = self._request("tools/call", {"name": tool, "arguments": arguments})
        if result.get("isError"):
            raise ToolRefused(" ".join(c.get("text", "") for c in result.get("content", [])))
        return result["structuredContent"]

    def wait(
        self, job_id: str, until: Callable[[Dict[str, Any]], bool], timeout: float
    ) -> Dict[str, Any]:
        """Poll job_status until *until* holds or the job has ended."""
        deadline = time.monotonic() + timeout
        shown = time.monotonic()
        while True:
            status = self.call("job_status", job_id=job_id)
            message = status.get("message")
            if message and status["state"] == "running" and time.monotonic() - shown > 5.0:
                shown = time.monotonic()
                print(f"         ... {message}"[:110], flush=True)
            if until(status) or status["state"] in ENDED:
                return status
            if time.monotonic() > deadline:
                raise CheckAborted(
                    _("Job {id} ({tool}) is still {state} after {n:.0f} s").format(
                        id=job_id, tool=status["tool"], state=status["state"], n=timeout
                    )
                )
            time.sleep(0.5)


class Session:
    """What the checks share."""

    def __init__(self, work: Path, report: Report, job_timeout: float) -> None:
        self.work = work
        self.report = report
        self.job_timeout = job_timeout
        self.root = work / "root"
        self.raw = self.root / "raw"
        self.dataset = self.root / "dataset"
        self.models = self.root / "models"

    def server(self, *options: str, roots: Optional[Sequence[Path]] = None) -> Server:
        return Server(self.work, roots or [self.root], *options)

    def refused(self, server: Server, name: str, tool: str, **arguments: Any) -> None:
        try:
            result = server.call(tool, **arguments)
        except ToolRefused:
            self.report.check(name, True)
            return
        self.report.check(name, False, result)
        if "job_id" in result:
            server.call("job_cancel", job_id=result["job_id"])

    def run_job(self, server: Server, name: str, tool: str, **arguments: Any) -> Dict[str, Any]:
        """Run a job to its end and return its result. The next checks depend on it."""
        try:
            job_id = server.call(tool, **arguments)["job_id"]
        except ToolRefused as e:
            self.report.check(name, False, e)
            raise CheckAborted(name) from e
        status = server.wait(job_id, lambda s: False, self.job_timeout)
        self.report.require(name, status["state"] == "succeeded", self.failure(server, status))
        return status["result"] or {}

    @staticmethod
    def failure(server: Server, status: Dict[str, Any]) -> str:
        """What there is to say about a job that did not succeed."""
        if status["state"] == "succeeded":
            return ""
        log = server.call("job_log", job_id=status["job_id"], lines=25)["lines"]
        return "\n".join([f"state={status['state']} error={status['error']}", *log])


def server_environment(work: Path) -> Dict[str, str]:
    """This process's environment, with jobs and logs of the server kept in *work*."""
    return {**os.environ, "MODELBUILDER_TEST_APP_DATA": str(work / "app_data")}


def make_images(raw: Path) -> None:
    """
    Two classes told apart by their color. Each also holds an exact copy of one image and one
    image under 80 px, which data_deduplicate has to delete.
    """
    from PIL import Image

    rng = random.Random(0)
    for name, color in zip(CLASSES, ((40, 60, 200), (200, 60, 40))):
        folder = raw / name
        folder.mkdir(parents=True)
        for i in range(IMAGES_PER_CLASS + 1):
            size = 320 if i < IMAGES_PER_CLASS else 60
            noise = Image.frombytes("RGB", (20, 20), rng.randbytes(20 * 20 * 3))
            plain = Image.new("RGB", (size, size), color)
            Image.blend(plain, noise.resize((size, size)), 0.4).save(folder / f"{name}_{i:03d}.png")
        shutil.copyfile(folder / f"{name}_000.png", folder / f"{name}_copy.png")


def files_below(folder: Path) -> Set[Tuple[str, int]]:
    return {
        (str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*.jpg") if p.is_file()
    }


def mb_json(work: Path, *arguments: str) -> Dict[str, Any]:
    """The result of an ``mb`` command run directly."""
    done = subprocess.run(
        [sys.executable, "-m", "mb.cli", *arguments, "--json"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        cwd=REPO_ROOT,
        env={**server_environment(work), "PYTHONIOENCODING": "utf-8"},
    )
    try:
        envelope = json.loads(done.stdout)
    except ValueError:
        tail = done.stderr.decode("utf-8", errors="replace")[-1500:]
        raise CheckAborted(f"mb {' '.join(arguments)}: {tail}") from None
    return envelope.get("result") or {}


# --- processes of the jobs


def job_processes(work: Path, job_id: Optional[str] = None) -> List[Any]:
    """The living processes of one job or of all, with their descendants."""
    import psutil

    found: List[Any] = []
    for file in (work / "app_data" / "jobs").glob(f"{job_id or '*'}/job.json"):
        try:
            job = json.loads(file.read_text(encoding="utf-8"))
            process = psutil.Process(job["pid"])
            # Process ids are reused.
            if abs(process.create_time() - job["process_created"]) <= 1.0:
                found += [process, *process.children(recursive=True)]
        except (OSError, ValueError, KeyError, psutil.Error):
            continue
    return found


def gpu_process_ids() -> Optional[Set[int]]:
    """The processes that compute on an NVIDIA GPU, or None if that cannot be found out."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return None
    done = subprocess.run(
        [tool, "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, errors="replace",
    )
    if done.returncode != 0:
        return None
    return {int(line) for line in done.stdout.split() if line.isdigit()}


def end_jobs(work: Path) -> None:
    """End what is still running, for instance after an abort."""
    import psutil

    left = job_processes(work)
    for process in left:
        try:
            process.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(left, timeout=10)


# --- the checks


def check_tool_lists(s: Session) -> None:
    s.report.section(_("Tools per permission"))
    for options, expected in (
        ((), READ_TOOLS),
        (("--allow-write",), READ_TOOLS | WRITE_TOOLS),
        (("--allow-train",), READ_TOOLS | TRAIN_TOOLS),
    ):
        name = _("{options}: {n} tools").format(
            options=" ".join(options) or _("no option"), n=len(expected)
        )
        server = s.server(*options)
        with server:
            found = server.tools()
            s.report.check(name, found == expected, sorted(found ^ expected))
            if not options:
                s.refused(
                    server, _("A tool that is not offered cannot be called"),
                    "data_convert", raw_data_dir=str(s.raw),
                )
                s.refused(
                    server, _("A path outside the root folders is refused"),
                    "info_dataset", data_dir=str(s.work),
                )
                s.refused(
                    server, _("A path that leaves the root folder with '..' is refused"),
                    "info_dataset", data_dir=str(s.root / ".."),
                )


def check_data_tools(s: Session) -> None:
    s.report.section(_("Preparing data (--allow-write)"))
    with s.server("--allow-write") as server:
        raw = str(s.raw)
        space = server.call("estimate_space", operation="convert", raw_data_dir=raw)
        s.report.check(_("estimate_space answers"), space["ok"], space)

        converted = s.run_job(server, "data_convert", "data_convert", raw_data_dir=raw)
        run_id = converted["run_id"]
        before = files_below(s.raw)
        expected = len(CLASSES) * (IMAGES_PER_CLASS + 2)
        s.report.check(_("Every image was converted"), len(before) == expected, len(before))

        listed = s.run_job(
            server, _("data_deduplicate with list_only"),
            "data_deduplicate", raw_data_dir=raw, list_only=True, run_id=run_id,
        )
        s.report.check(
            _("list_only finds the duplicates"),
            len(listed["duplicate_groups"]) == len(CLASSES), listed["duplicate_groups"],
        )
        s.report.check(_("list_only changes no image"), files_below(s.raw) == before)

        s.run_job(
            server, "data_deduplicate", "data_deduplicate", raw_data_dir=raw, run_id=run_id
        )
        left = len(files_below(s.raw))
        s.report.check(
            _("Duplicates and tiny images are gone, all others are left"),
            left == len(CLASSES) * IMAGES_PER_CLASS, left,
        )

        arguments = {
            "raw_data_dir": raw,
            "data_dir": str(s.dataset),
            "test_per_class": TEST_PER_CLASS,
            "test_split_mode": "fixed",
            "seed": 0,
            "run_id": run_id,
            # The folders were made by this script, so there is nobody to ask.
            "confirm_same_drive": True,
        }
        s.run_job(server, "data_create_dataset", "data_create_dataset", **arguments)
        counts = {
            f"{split}/{name}": len(files_below(s.dataset / split / name))
            for split in ("train", "test") for name in CLASSES
        }
        wanted = {
            f"{split}/{name}": n
            for split, n in (("train", IMAGES_PER_CLASS - TEST_PER_CLASS), ("test", TEST_PER_CLASS))
            for name in CLASSES
        }
        s.report.require(_("The dataset has the expected split"), counts == wanted, counts)
        s.refused(
            server, _("An existing dataset is refused without overwrite"),
            "data_create_dataset", **arguments,
        )


def train_settings(**changes: Any) -> Dict[str, Any]:
    return {
        "model_type": "image_classification",
        "architecture": ARCHITECTURE,
        "frozen_epochs": 1,
        "unfrozen_epochs": 1,
        "batch_size": 8,
        "image_size": 224,
        # Loader processes, which have to end with the job.
        "num_workers": 2,
        **changes,
    }


def check_training(s: Session) -> Path:
    """Returns the trained model."""
    s.report.section(_("Training (--allow-train)"))
    with s.server("--allow-train") as server:
        result = s.run_job(
            server, _("A short training runs to its end"), "train",
            settings=train_settings(), data_dir=str(s.dataset), output_dir=str(s.models / "short"),
        )
    model = Path(result["model_path"])
    s.report.require(_("The model file exists"), model.is_file(), model)
    return model


def check_reading(
    s: Session, server: Server, model: Optional[Path], dataset: Optional[Path]
) -> None:
    """Compares the info tools with ``mb info``."""
    if model is not None:
        start = time.monotonic()
        answer = server.call("info_model", path=str(model))
        s.report.note(_("info_model took {n:.1f} s").format(n=time.monotonic() - start))
        direct = mb_json(s.work, "info", "model", f"--path={model}")
        same_as_command(s, "info_model", answer, direct)
        s.report.check(
            _("info_model could read the contents"),
            answer["details_error"] is None, answer["details_error"],
        )
    if dataset is not None:
        start = time.monotonic()
        answer = server.call("info_dataset", data_dir=str(dataset))
        s.report.note(_("info_dataset took {n:.1f} s").format(n=time.monotonic() - start))
        direct = mb_json(s.work, "info", "dataset", f"--data-dir={dataset}")
        same_as_command(s, "info_dataset", answer, direct)


def same_as_command(s: Session, tool: str, answer: Dict[str, Any], direct: Dict[str, Any]) -> None:
    name = _("{tool} agrees with mb info").format(tool=tool)
    # Lists the server shortened are named in "truncated", by a path that begins with the key.
    shortened = {path.replace("[", ".").split(".")[0] for path in answer["truncated"]}
    different = {
        key: (value, direct.get(key))
        for key, value in answer.items()
        if key != "truncated" and key not in shortened and value != direct.get(key)
    }
    s.report.check(name, not different, different)


def check_disconnect(
    s: Session, roots: Sequence[Path], model: Path, dataset: Path, architecture: str
) -> None:
    """A job goes on without the client, and a later session finds its result."""
    s.report.section(_("Disconnecting during a job"))
    with s.server(roots=roots) as server:
        job_id = server.call(
            "evaluate_metrics",
            model=str(model), data_dir=str(dataset / "test"), architecture=architecture,
        )["job_id"]
        status = server.wait(job_id, lambda st: st["state"] == "running", s.job_timeout)
        was_running = status["state"] == "running"
        s.report.check(_("The server ends when the client disconnects"), server.close())
    if not was_running:
        s.report.skip(
            _("The job goes on after that"),
            _("It had already ended before the client disconnected: {state}").format(
                state=status["state"]
            ),
        )
    with s.server(roots=roots) as server:
        s.report.check(
            _("A new session lists the job"),
            job_id in {j["job_id"] for j in server.call("job_list", limit=100)["jobs"]},
        )
        status = server.wait(job_id, lambda st: False, s.job_timeout)
        s.report.require(
            _("A new session gets the result"),
            status["state"] == "succeeded", s.failure(server, status),
        )
        total = server.call("info_dataset", data_dir=str(dataset))["splits"]["test"]["total"]
        n_samples = status["result"]["n_samples"]
        s.report.check(
            _("Every test image was evaluated"), n_samples == total, f"{n_samples} / {total}"
        )
        s.report.note(
            _("Accuracy: {n:.1f} %").format(n=status["result"]["accuracy_percent"])
        )
        after = server.call("job_cancel", job_id=job_id)
        s.report.check(
            _("Cancelling a finished job leaves it as it is"), after["state"] == "succeeded", after
        )


def check_conversion(s: Session, model: Path) -> None:
    s.report.section(_("Converting a model (--allow-write)"))
    onnx = all(importlib.util.find_spec(m) for m in ("onnx", "onnxscript"))
    target = "onnx" if onnx else "safetensors"
    output = s.models / f"converted.{target}"
    arguments = {
        "model": str(model),
        "output": str(output),
        "target": target,
        "architecture": ARCHITECTURE,
        "num_classes": len(CLASSES),
    }
    with s.server("--allow-write") as server:
        s.run_job(
            server, _("convert_model to {target}").format(target=target),
            "convert_model", **arguments,
        )
        s.report.check(_("The converted file exists"), output.is_file(), output)
        s.refused(
            server, _("A second conversion is refused without overwrite"),
            "convert_model", **arguments,
        )
        s.run_job(
            server, _("A second conversion runs with overwrite"),
            "convert_model", **arguments, overwrite=True,
        )


def check_cancel_and_resume(s: Session) -> None:
    import psutil

    s.report.section(_("Cancelling and resuming a training (--allow-train)"))
    output = s.models / "cancelled"
    call = {"data_dir": str(s.dataset), "output_dir": str(output)}
    with s.server("--allow-train") as server:
        # Far more epochs than can finish before the cancellation.
        settings = train_settings(unfrozen_epochs=5000)
        job_id = server.call("train", settings=settings, **call)["job_id"]
        status = server.wait(
            job_id,
            lambda st: st["fraction"] is not None and any(output.glob("checkpoint_epoch_*.json")),
            s.job_timeout,
        )
        s.report.require(
            _("The training reports progress and writes a checkpoint"),
            status["state"] == "running", s.failure(server, status),
        )
        processes = job_processes(s.work, job_id)
        s.report.note(_("The job has {n} processes").format(n=len(processes)))
        on_gpu = {p.pid for p in processes} & (gpu_process_ids() or set())

        start = time.monotonic()
        server.call("job_cancel", job_id=job_id)
        status = server.wait(job_id, lambda st: False, CANCEL_TIMEOUT)
        s.report.check(
            _("The job is cancelled"), status["state"] == "cancelled", s.failure(server, status)
        )
        s.report.note(_("That took {n:.1f} s").format(n=time.monotonic() - start))
        left = psutil.wait_procs(processes, timeout=EXIT_TIMEOUT)[1]
        s.report.check(_("None of its processes is left"), not left, left)
        name = _("Its GPU memory is free")
        if on_gpu:
            still = on_gpu & (gpu_process_ids() or set())
            s.report.check(name, not still, still)
        else:
            s.report.skip(name, _("nvidia-smi showed no process of this job on a GPU."))

        partial = status.get("partial_result") or {}
        checkpoint = Path(partial.get("last_checkpoint") or "")
        s.report.require(
            _("partial_result names the last checkpoint"),
            checkpoint.suffix == ".pth" and checkpoint.is_file(), partial,
        )

        done = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
        settings = train_settings(
            unfrozen_epochs=done["unfrozen_epochs_completed"] + 1, resume_from=str(checkpoint)
        )
        s.refused(
            server, _("Resuming in the same folder is refused without overwrite"),
            "train", settings=settings, **call,
        )
        job_id = server.call("train", settings=settings, overwrite=True, **call)["job_id"]
        status = server.wait(job_id, lambda st: False, s.job_timeout)
        s.report.require(
            _("The resumed training runs to its end"),
            status["state"] == "succeeded", s.failure(server, status),
        )
        log = server.call("job_log", job_id=job_id, lines=1000)["lines"]
        s.report.check(
            _("It continued from the checkpoint"),
            any("Loaded checkpoint from" in line and checkpoint.name in line for line in log),
            "\n".join(log[-25:]),
        )
        s.report.check(
            _("The finished model exists"), Path(status["result"]["model_path"]).is_file()
        )


def run_all(s: Session) -> None:
    make_images(s.raw)
    check_tool_lists(s)
    check_data_tools(s)
    model = check_training(s)
    s.report.section(_("Inspecting"))
    with s.server() as server:
        check_reading(s, server, model, s.dataset)
    check_disconnect(s, [s.root], model, s.dataset, ARCHITECTURE)
    check_conversion(s, model)
    check_cancel_and_resume(s)


def run_on_own(
    s: Session, model: Optional[Path], dataset: Optional[Path], architecture: Optional[str]
) -> None:
    roots = [*([model.parent] if model else []), *([dataset] if dataset else [])]
    s.report.section(_("Inspecting"))
    with s.server(roots=roots) as server:
        s.report.check(_("Only the reading tools are offered"), server.tools() == READ_TOOLS)
        check_reading(s, server, model, dataset)
    if model and dataset and architecture:
        check_disconnect(s, roots, model, dataset, architecture)
    else:
        s.report.skip(
            _("Evaluation"), _("It needs --model, --dataset and --architecture.")
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=_("Checks the MCP server end to end, with test data of its own."),
    )
    parser.add_argument(
        "--model", type=Path,
        help=_("Run only the read-only checks, on this PyTorch model (.pth, .pt)"),
    )
    parser.add_argument(
        "--dataset", type=Path,
        help=_("Run only the read-only checks, on this dataset with train/ and test/"),
    )
    parser.add_argument("--architecture", help=_("Architecture of --model, for the evaluation"))
    parser.add_argument(
        "--work-dir", type=Path,
        help=_("Folder for test data, jobs and logs; must be new or empty (default: temporary)"),
    )
    parser.add_argument(
        "--keep", action="store_true",
        help=_("Keep that folder; after a failure it is always kept"),
    )
    parser.add_argument(
        "--job-timeout", type=float, default=1800.0, metavar="SECONDS",
        help=_("Longest time to wait for one job (default: %(default)s)"),
    )
    args = parser.parse_args()
    if args.model is not None and not args.model.is_file():
        parser.error(_("File not found: {path}").format(path=args.model))
    if args.dataset is not None and not args.dataset.is_dir():
        parser.error(_("Folder not found: {path}").format(path=args.dataset))
    if args.work_dir is not None and args.work_dir.exists():
        if not args.work_dir.is_dir() or any(args.work_dir.iterdir()):
            parser.error(_("Not an empty folder: {path}").format(path=args.work_dir))
    return args


def main() -> int:
    args = parse_arguments()
    if hasattr(sys.stdout, "reconfigure"):
        # Paths and log lines can hold characters the console's encoding lacks.
        sys.stdout.reconfigure(errors="replace")
    missing = [m for m in ("mcp", "psutil", "torch") if importlib.util.find_spec(m) is None]
    if missing:
        print(
            _('Missing: {names}. Install with: pip install -e ".[mcp,pytorch]"').format(
                names=", ".join(missing)
            )
        )
        return 1

    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        work = args.work_dir.resolve()
    else:
        work = Path(tempfile.mkdtemp(prefix="mb_mcp_check_")).resolve()
    (work / "root").mkdir()
    (work / "app_data").mkdir()
    print(_("Working folder: {path}").format(path=work))

    report = Report()
    session = Session(work, report, args.job_timeout)
    try:
        if args.model is not None or args.dataset is not None:
            run_on_own(
                session,
                args.model.resolve() if args.model else None,
                args.dataset.resolve() if args.dataset else None,
                args.architecture,
            )
        else:
            run_all(session)
    except CheckAborted as e:
        if str(e) not in report.failures:
            report.check(_("The run could be completed"), False, e)
        report.note(_("The remaining checks were left out."))
    except ToolRefused as e:
        report.check(_("Every tool call was accepted"), False, e)
        report.note(_("The remaining checks were left out."))
    except KeyboardInterrupt:
        report.check(_("The run could be completed"), False, _("Interrupted"))
    finally:
        end_jobs(work)

    print(
        "\n" + _("{ok} passed, {failed} failed, {skipped} skipped").format(
            ok=report.passed, failed=len(report.failures), skipped=report.skipped
        )
    )
    if args.keep or report.failures:
        print(_("Kept: {path}").format(path=work))
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
