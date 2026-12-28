"""Tools of the MCP server, called in memory through the SDK's client."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("psutil")
pytest.importorskip("mcp.server.mcpserver")

import anyio
from mcp import Client

from mb.mcp_server.commands import CommandFailed, CommandRunner
from mb.mcp_server.results import limit_lists
from mb.mcp_server.server import create_server

TOOLS = {
    "info_model",
    "info_dataset",
    "estimate_space",
    "text_verify",
    "text_compare_runs",
    "evaluate_metrics",
    "evaluate_misclassified",
    "evaluate_compare",
    "job_status",
    "job_list",
    "job_log",
    "job_cancel",
}


class _Served:
    def __init__(self, root: Path, jobs_dir: Path) -> None:
        self.root = root
        self.server, self.jobs = create_server([root], jobs_dir=jobs_dir)

    def tools(self) -> list:
        async def run():
            async with Client(self.server) as client:
                return (await client.list_tools()).tools

        return anyio.run(run)

    def call(self, name: str, **arguments: Any):
        async def run():
            async with Client(self.server) as client:
                return await client.call_tool(name, arguments)

        return anyio.run(run)

    def ok(self, name: str, **arguments: Any) -> dict:
        result = self.call(name, **arguments)
        assert not result.is_error, result.content
        return result.structured_content

    def error(self, name: str, **arguments: Any) -> str:
        result = self.call(name, **arguments)
        assert result.is_error
        return result.content[0].text


@pytest.fixture
def served(tmp_path: Path) -> _Served:
    root = tmp_path / "root"
    for split, n in (("train", 2), ("test", 1)):
        folder = root / "data" / split / "cats"
        folder.mkdir(parents=True)
        for i in range(n):
            (folder / f"{i}.jpg").write_bytes(b"x")
    (root / "m.pth").write_bytes(b"x")
    (tmp_path / "outside.pth").write_bytes(b"x")
    return _Served(root, tmp_path / "jobs")


def _evaluation(served: _Served, **changes: Any) -> dict:
    return {
        "model": str(served.root / "m.pth"),
        "data_dir": str(served.root / "data" / "test"),
        "architecture": "resnet18",
        **changes,
    }


def test_tool_list(served: _Served) -> None:
    tools = served.tools()
    assert {t.name for t in tools} == TOOLS
    for tool in tools:
        assert tool.description and tool.output_schema and tool.annotations


def test_info_dataset_runs_the_command(served: _Served) -> None:
    result = served.ok("info_dataset", data_dir=str(served.root / "data"))
    assert result["splits"]["train"]["classes"] == [{"name": "cats", "count": 2}]
    assert result["truncated"] == {}


def test_command_errors_reach_the_client(served: _Served) -> None:
    message = served.error("text_compare_runs", runs=[str(served.root / "data")])
    assert "not_found" in message


def test_paths_outside_are_refused(served: _Served, tmp_path: Path) -> None:
    served.error("info_model", path=str(tmp_path / "outside.pth"))
    served.error("info_dataset", data_dir=str(served.root / ".."))
    served.error("evaluate_metrics", **_evaluation(served, model=str(tmp_path / "outside.pth")))
    # The label schema lies beside the split, here outside the root.
    served.error(
        "evaluate_metrics", **_evaluation(served, data_dir=str(served.root), label_mode="multi_label")
    )
    assert served.jobs.list() == []


@pytest.mark.parametrize("name", ["m.keras", "m.h5", "m.bin"])
def test_other_model_files_are_not_evaluated(served: _Served, name: str) -> None:
    (served.root / name).write_bytes(b"x")
    served.error("evaluate_metrics", **_evaluation(served, model=str(served.root / name)))


def test_values_are_not_read_as_options(served: _Served) -> None:
    served.error("evaluate_metrics", **_evaluation(served, positive_classes=["--output"]))
    served.error("evaluate_metrics", **_evaluation(served, device="--output=x"))
    served.error("evaluate_metrics", **_evaluation(served, architecture="--output"))
    assert served.jobs.list() == []


def test_evaluation_becomes_a_queued_job(served: _Served) -> None:
    started = served.ok(
        "evaluate_metrics", **_evaluation(served, positive_classes=["cats"], device=None)
    )
    assert started["state"] == "queued"
    job_id = started["job_id"]
    argv = served.jobs.get(job_id).data["argv"]
    assert "--framework=pytorch" in argv
    assert "--architecture=resnet18" in argv
    assert argv[argv.index("--positive-classes") + 1] == "cats"

    from mb.cli import create_parser

    args = create_parser().parse_args(argv)
    assert args.positive_classes == ["cats"]
    assert args.job_dir == served.jobs.get(job_id).path

    assert served.ok("job_status", job_id=job_id)["result"] is None
    assert served.ok("job_list")["total"] == 1
    assert served.ok("job_log", job_id=job_id)["lines"] == []
    assert served.ok("job_cancel", job_id=job_id)["state"] == "cancelled"


@pytest.mark.parametrize("tool", ["evaluate_misclassified", "evaluate_compare"])
def test_other_evaluations_build_valid_commands(served: _Served, tool: str) -> None:
    from mb.cli import create_parser

    arguments = _evaluation(served)
    if tool == "evaluate_compare":
        model, architecture = arguments.pop("model"), arguments.pop("architecture")
        arguments.update(
            model_a=model, model_b=model, architecture_a=architecture, architecture_b="resnet34"
        )
    job_id = served.ok(tool, **arguments)["job_id"]
    args = create_parser().parse_args(served.jobs.get(job_id).data["argv"])
    assert args.output is None
    assert args.framework == "pytorch"


def test_unknown_job(served: _Served) -> None:
    served.error("job_status", job_id="nope")


def test_lists_are_limited_with_their_full_length() -> None:
    totals: dict = {}
    value = {"a": [1, 2, 3], "b": {"c": [[1, 2, 3], [4]]}}
    assert limit_lists(value, 2, totals) == {"a": [1, 2], "b": {"c": [[1, 2], [4]]}}
    assert totals == {"a": 3, "b.c[]": 3}


def test_cancelled_call_ends_its_process(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list = []

    def start(_cmd: list) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        started.append(proc)
        return proc

    monkeypatch.setattr(CommandRunner, "_start", staticmethod(start))

    async def run() -> None:
        with anyio.move_on_after(0.5) as scope:
            await CommandRunner().run([])
        assert scope.cancelled_caught

    anyio.run(run)
    started[0].wait(timeout=10)


def test_command_without_json_output_fails() -> None:
    with pytest.raises(CommandFailed, match="boom"):
        CommandRunner._result(3, b"", b"boom")
