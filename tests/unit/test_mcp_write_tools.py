"""Tools of the MCP server that need ``--allow-write`` or ``--allow-train``. No job is run here."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("psutil")
pytest.importorskip("mcp.server.mcpserver")

import anyio
from mcp import Client

from mb.cli import create_parser
from mb.mcp_server.server import create_server
from mb.models.types import ModelType
from mb.utils.job_dir import RESULT_FILE

WRITE_TOOLS = {
    "data_gather",
    "data_convert",
    "data_deduplicate",
    "data_upscale",
    "data_create_dataset",
    "convert_model",
    "export_bundle",
    "text_evaluate",
    "text_score",
}


class _Served:
    def __init__(
        self,
        root: Path,
        jobs_dir: Path,
        *more: Path,
        allow_write: bool = True,
        allow_train: bool = False,
    ) -> None:
        self.root = root
        self.server, self.jobs = create_server(
            [root, *more], allow_write=allow_write, allow_train=allow_train, jobs_dir=jobs_dir
        )

    def tools(self) -> dict:
        async def run():
            async with Client(self.server) as client:
                return {t.name: t for t in (await client.list_tools()).tools}

        return anyio.run(run)

    def call(self, name: str, arguments: dict):
        async def run():
            async with Client(self.server) as client:
                return await client.call_tool(name, arguments)

        return anyio.run(run)

    def parsed(self, name: str, **arguments: Any) -> Namespace:
        """Queue a job and parse its command line the way ``mb`` will."""
        result = self.call(name, arguments)
        assert not result.is_error, result.content
        job = self.jobs.get(result.structured_content["job_id"])
        return create_parser().parse_args(job.data["argv"])

    def refused(self, name: str, **arguments: Any) -> str:
        before = len(self.jobs.list())
        result = self.call(name, arguments)
        assert result.is_error
        assert len(self.jobs.list()) == before
        return result.content[0].text


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    (root / "source" / "a").mkdir(parents=True)
    (root / "raw" / "cats").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    (root / "m.pth").write_bytes(b"x")
    (root / "terms.txt").write_text("x\n", encoding="utf-8")
    _write_run(root / "run", {"backend": "char_ngram_linear"})
    return root


@pytest.fixture
def served(root: Path, tmp_path: Path) -> _Served:
    return _Served(root, tmp_path / "jobs")


def _write_run(run: Path, meta: dict) -> None:
    (run / "model").mkdir(parents=True)
    (run / "model" / "backend.json").write_text(json.dumps(meta), encoding="utf-8")


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not available")


def _onnx(root: Path, **changes: Any) -> dict:
    return {
        "model": str(root / "m.pth"),
        "output": str(root / "out" / "m.onnx"),
        "target": "onnx",
        "architecture": "resnet18",
        "num_classes": 2,
        **changes,
    }


def _bundle(root: Path, **changes: Any) -> dict:
    return {
        "model": str(root / "m.pth"),
        "output_dir": str(root / "bundle"),
        "architecture": "resnet18",
        "num_classes": 2,
        **changes,
    }


def test_write_tools_need_the_option(root: Path, tmp_path: Path) -> None:
    read_only = set(_Served(root, tmp_path / "j1", allow_write=False).tools())
    writing = _Served(root, tmp_path / "j2").tools()
    assert not read_only & WRITE_TOOLS
    assert set(writing) - read_only == WRITE_TOOLS
    for name in WRITE_TOOLS:
        assert not writing[name].annotations.read_only_hint
        assert writing[name].description and writing[name].output_schema
    assert writing["data_deduplicate"].annotations.destructive_hint


def test_gather_passes_every_path(served: _Served) -> None:
    root = served.root.resolve()
    args = served.parsed(
        "data_gather",
        source_dir=str(root / "source"),
        subdirs=["a"],
        target_dir=str(root / "raw" / "cats"),
        target_count=5,
        subdir_weights={"a": 2},
    )
    assert args.subdirs == ["a"]
    assert args.source_dir == root / "source"
    assert args.target_dir == root / "raw" / "cats"
    assert args.raw_data_dir == root / "raw"
    assert args.rejected_dir == root / "raw" / "rejected"
    assert args.subdir_weights.startswith("a:2")
    assert args.model_type == "image_classification"


@pytest.mark.parametrize("subdir", ["..", "a/../../raw", "/etc", "--config", "missing"])
def test_gather_refuses_other_subfolders(served: _Served, subdir: str) -> None:
    served.refused(
        "data_gather",
        source_dir=str(served.root / "source"),
        subdirs=[subdir],
        target_dir=str(served.root / "raw" / "cats"),
        target_count=5,
    )


def test_gather_refuses_the_root_as_target(served: _Served) -> None:
    """The cache file beside the target would lie outside."""
    served.refused(
        "data_gather",
        source_dir=str(served.root / "source"),
        subdirs=["a"],
        target_dir=str(served.root),
        target_count=5,
    )


def test_other_data_steps(served: _Served) -> None:
    raw = str(served.root / "raw")
    assert served.parsed("data_convert", raw_data_dir=raw, run_id="r_1").run_id == "r_1"
    assert not served.parsed("data_deduplicate", raw_data_dir=raw).list_only
    assert served.parsed("data_deduplicate", raw_data_dir=raw, list_only=True).list_only
    assert served.parsed("data_upscale", review_dir=raw).review_dir == Path(raw).resolve()
    # Passed as --run-id=--yes, so it stays a value.
    assert served.parsed("data_convert", raw_data_dir=raw, run_id="--yes").run_id == "--yes"
    for run_id in ("../x", "a b", ""):
        served.refused("data_convert", raw_data_dir=raw, run_id=run_id)


def test_create_dataset_options(served: _Served) -> None:
    root = served.root.resolve()
    call = {"raw_data_dir": str(root / "raw"), "data_dir": str(root / "data")}
    args = served.parsed("data_create_dataset", **call)
    assert (args.raw_data_dir, args.data_dir) == (root / "raw", root / "data")
    assert not args.yes and not args.balance_train
    assert not args.allow_external_storage and not args.skip_space_check
    args = served.parsed(
        "data_create_dataset",
        **call,
        confirm_same_drive=True,
        test_split_mode="dataset-weighted",
        seed=0,
    )
    assert args.yes and args.seed == 0 and args.test_split_mode == "dataset-weighted"


def test_create_dataset_keeps_existing_data(served: _Served) -> None:
    root = served.root
    call = {"raw_data_dir": str(root / "raw"), "data_dir": str(root / "data")}
    (root / "data").mkdir()
    served.parsed("data_create_dataset", **call)
    (root / "data" / "train").mkdir()
    assert "overwrite" in served.refused("data_create_dataset", **call)
    served.parsed("data_create_dataset", **call, overwrite=True)
    served.refused("data_create_dataset", **{**call, "data_dir": str(root / "raw" / "data")})


def test_create_dataset_does_not_search_above_the_root(root: Path, tmp_path: Path) -> None:
    data = tmp_path / "datasets"
    data.mkdir()
    served = _Served(root / "raw", tmp_path / "jobs", data)
    call = {"raw_data_dir": str(root / "raw"), "data_dir": str(data / "d")}
    served.refused("data_create_dataset", **call)
    (root / "raw" / "snapshot_r.json").write_text("{}", encoding="utf-8")
    served.parsed("data_create_dataset", **call)
    served.refused("data_create_dataset", **call, run_id="other")


def test_convert_model_command(served: _Served) -> None:
    args = served.parsed(
        "convert_model",
        **_onnx(served.root, class_names=["cat", "dog"], quantize=["fp16", "int8", "fp16"]),
    )
    assert args.framework == "pytorch"
    assert args.class_names == ["cat", "dog"]
    assert args.quantize == ["fp16", "int8"]
    assert not args.allow_unsafe_load
    args = served.parsed(
        "convert_model",
        model=str(served.root / "m.pth"),
        output=str(served.root / "m.safetensors"),
        target="safetensors",
    )
    assert args.architecture is None


def test_convert_model_refuses_bad_input(served: _Served, tmp_path: Path) -> None:
    root = served.root
    (root / "m.h5").write_bytes(b"x")
    for changes in (
        {"model": str(root / "m.h5")},
        {"output": str(tmp_path / "outside" / "m.onnx")},
        {"output": str(root / "m.pth")},
        {"architecture": None},
        {"num_classes": 3, "class_names": ["cat", "dog"]},
        {"class_names": ["cat", "--allow-unsafe-load"]},
        {"target": "safetensors", "output": str(root / "m.safetensors"), "quantize": ["int8"]},
    ):
        served.refused("convert_model", **_onnx(root, **changes))


@pytest.mark.parametrize("name", ["m.onnx", "m.onnx.data", "m.fp16.onnx"])
def test_convert_model_replaces_only_with_overwrite(served: _Served, name: str) -> None:
    (served.root / "out").mkdir()
    (served.root / "out" / name).write_bytes(b"x")
    call = _onnx(served.root, quantize=["fp16"])
    assert "overwrite" in served.refused("convert_model", **call)
    served.parsed("convert_model", **call, overwrite=True)


def test_overwrite_does_not_follow_links_outside(served: _Served, tmp_path: Path) -> None:
    (served.root / "out").mkdir()
    victim = tmp_path / "outside" / "victim"
    victim.write_bytes(b"x")
    _link(served.root / "out" / "m.fp16.onnx", victim)
    served.refused("convert_model", **_onnx(served.root, quantize=["fp16"], overwrite=True))


def test_export_bundle(served: _Served) -> None:
    root = served.root
    args = served.parsed("export_bundle", **_bundle(root))
    assert args.no_config_paths and args.data_dir is None and args.snapshot is None
    served.refused("export_bundle", **_bundle(root, data_dir=str(root / ".." / "outside")))
    (root / "bundle").mkdir()
    (root / "bundle" / "notes.txt").write_text("x", encoding="utf-8")
    served.parsed("export_bundle", **_bundle(root))
    (root / "bundle" / "model_manifest.json").write_text("{}", encoding="utf-8")
    served.refused("export_bundle", **_bundle(root))
    served.parsed("export_bundle", **_bundle(root, overwrite=True))


def test_text_evaluate(served: _Served) -> None:
    call = {"run": str(served.root / "run"), "data_dir": str(served.root / "source")}
    args = served.parsed("text_evaluate", **call)
    assert args.data_dir == (served.root / "source").resolve()
    (served.root / "run" / "metrics.json").write_text("{}", encoding="utf-8")
    served.refused("text_evaluate", **call)
    served.parsed("text_evaluate", **call, overwrite=True)


def test_text_score(served: _Served) -> None:
    root = served.root
    call = {"run": str(root / "run"), "input": str(root / "terms.txt")}
    args = served.parsed("text_score", **call, output=str(root / "scores.tsv"))
    assert args.output == (root / "scores.tsv").resolve()
    served.refused("text_score", **call, output=str(root / "run" / "config.yaml"), overwrite=True)
    (root / "in.tsv").write_text("x\n", encoding="utf-8")
    same = {"input": str(root / "in.tsv"), "output": str(root / "in.tsv")}
    served.refused("text_score", run=str(root / "run"), **same, overwrite=True)


@pytest.mark.parametrize(
    "model_id, accepted",
    [("Qwen/Qwen3-Embedding-0.6B", True), ("../outside", False), ("/etc/model", False)],
)
def test_embedding_model_must_be_a_hub_name(
    served: _Served, model_id: str, accepted: bool
) -> None:
    _write_run(served.root / "probe", {"backend": "Embedding_Probe ", "model_id": model_id})
    call = {
        "run": str(served.root / "probe"),
        "input": str(served.root / "terms.txt"),
        "output": str(served.root / "scores.tsv"),
    }
    if accepted:
        served.parsed("text_score", **call)
    else:
        served.refused("text_score", **call)


def test_embedding_model_may_be_a_folder_in_a_root(served: _Served) -> None:
    folder = served.root / "embedding"
    folder.mkdir()
    _write_run(served.root / "probe", {"backend": "embedding_probe", "model_id": str(folder)})
    served.parsed(
        "text_score",
        run=str(served.root / "probe"),
        input=str(served.root / "terms.txt"),
        output=str(served.root / "scores.tsv"),
    )


# --- train

IMAGE = {"model_type": "image_classification", "architecture": "resnet18"}
TEXT = {"model_type": "text_classification"}
LORA = {
    "model_type": "image_generation_lora",
    "base_model": "org/model",
    "base_model_architecture": "flux",
}


@pytest.fixture
def training(root: Path, tmp_path: Path) -> _Served:
    return _Served(root, tmp_path / "jobs", allow_write=False, allow_train=True)


def _train(root: Path, settings: dict, **changes: Any) -> dict:
    call = {"data_dir": str(root / "raw"), "output_dir": str(root / "models")}
    return {"settings": settings, **call, **changes}


def test_train_needs_its_own_option(served: _Served, training: _Served) -> None:
    assert "train" not in served.tools()
    offered = training.tools()
    assert "train" in offered and not set(offered) & WRITE_TOOLS
    hints = offered["train"].annotations
    assert hints.destructive_hint and hints.open_world_hint and not hints.read_only_hint


def test_settings_name_every_model_type_and_known_options() -> None:
    from typing import get_args

    from mb.mcp_server import train_tools as tools

    classes = (
        tools.ImageClassifierSettings,
        tools.TextClassifierSettings,
        tools.ImageLoraSettings,
    )
    names = [get_args(c.model_fields["model_type"].annotation)[0] for c in classes]
    assert names == [
        ModelType.IMAGE_CLASSIFICATION.value,
        ModelType.TEXT_CLASSIFICATION.value,
        ModelType.IMAGE_GENERATION_LORA.value,
    ]
    options = vars(create_parser().parse_args(["train"]))
    fields = {name for c in classes for name in c.model_fields}
    assert fields - set(options) == {"backend", "model_id", "base_model"}


def test_train_image_classifier(training: _Served) -> None:
    root = training.root.resolve()
    settings = {
        **IMAGE,
        "frozen_epochs": 0,
        "unfrozen_epochs": 3,
        "frozen_lr": 0.00001,
        "batch_size": 8,
        "num_workers": 0,
        "label_mode": "multi_label",
        "optimizer": "adamw",
        "mixed_precision": "bf16",
        "restore_best": True,
        "resume_from": str(root / "m.pth"),
    }
    args = training.parsed("train", **_train(root, settings))
    assert args.model_type == "image_classification" and args.framework == "pytorch"
    assert args.data_dir == root / "raw" and args.output_dir == root / "models"
    assert args.architecture == "resnet18" and args.resume_from == root / "m.pth"
    assert (args.frozen_epochs, args.unfrozen_epochs, args.num_workers) == (0, 3, 0)
    assert args.frozen_lr == 0.00001 and args.label_mode == "multi_label"
    assert args.optimizer == "adamw" and args.mixed_precision == "bf16"
    assert args.restore_best and not args.gradient_checkpointing
    assert args.skip_snapshot_update and not args.allow_unsafe_load
    assert args.class_weighting is None


def test_train_text_classifier(training: _Served) -> None:
    root = training.root.resolve()
    (root / "models").mkdir()
    (root / "models" / "earlier_run").mkdir()
    args = training.parsed("train", **_train(root, {**TEXT, "epochs": 2, "seed": 1}))
    assert args.model_type == "text_classification"
    assert args.text_backend == "char_ngram_linear" and args.text_model_id is None
    assert (args.epochs, args.seed) == (2, 1)
    for model in ("org/model", str(root / "run")):
        settings = {**TEXT, "backend": "encoder_finetune", "model_id": model}
        assert training.parsed("train", **_train(root, settings)).text_model_id == model


def test_train_lora(training: _Served) -> None:
    root = training.root.resolve()
    settings = {**LORA, "base_model": str(root / "run"), "lora_rank": 4, "max_train_steps": 10}
    args = training.parsed("train", **_train(root, settings))
    assert args.model_type == "image_generation_lora" and args.architecture == str(root / "run")
    assert args.base_model_architecture == "flux"
    assert (args.lora_rank, args.max_train_steps) == (4, 10)


@pytest.mark.parametrize(
    "settings",
    [
        {**IMAGE, "architecture": "--config"},
        {**IMAGE, "lora_rank": 4},
        {**IMAGE, "allow_unsafe_load": True},
        {**IMAGE, "frozen_lr": 0},
        {**IMAGE, "resume_from": "/etc/checkpoint.pth"},
        {**TEXT, "model_id": "org/model"},
        {**TEXT, "backend": "embedding_probe"},
        {**TEXT, "backend": "encoder_finetune", "model_id": "../outside"},
        {**TEXT, "backend": "encoder_finetune", "model_id": "/etc"},
        {**LORA, "base_model": "--config"},
        {**LORA, "base_model_architecture": "stable_diffusion_xl"},
        {"model_type": "object_detection"},
    ],
)
def test_train_refuses_bad_settings(training: _Served, settings: dict) -> None:
    training.refused("train", **_train(training.root, settings))


@pytest.mark.parametrize("settings", [IMAGE, LORA])
def test_train_replaces_only_with_overwrite(training: _Served, settings: dict) -> None:
    models = training.root / "models"
    models.mkdir()
    training.parsed("train", **_train(training.root, settings))
    (models / "other.pth").write_bytes(b"x")
    assert "overwrite" in training.refused("train", **_train(training.root, settings))
    training.parsed("train", **_train(training.root, settings, overwrite=True))


def test_train_output_stays_in_place(training: _Served, tmp_path: Path) -> None:
    root = training.root
    outside = str(tmp_path / "outside")
    training.refused("train", **_train(root, IMAGE, output_dir=outside))
    training.refused("train", **_train(root, TEXT, data_dir=outside))
    training.refused("train", **_train(root, IMAGE, output_dir=str(root / "raw" / "train" / "m")))
    (root / "models").mkdir()
    victim = tmp_path / "outside" / "victim"
    victim.write_bytes(b"x")
    _link(root / "models" / "resnet18_model.pth", victim)
    training.refused("train", **_train(root, IMAGE, overwrite=True))


def test_job_status_names_what_a_failed_training_left(training: _Served) -> None:
    job_id = training.call("train", _train(training.root, IMAGE)).structured_content["job_id"]
    envelope = {
        "ok": False,
        "error": {"code": "failed", "message": "out of memory"},
        "partial_result": {"model_path": "m.pth"},
    }
    result_file = training.jobs.get(job_id).path / RESULT_FILE
    result_file.write_text(json.dumps(envelope), encoding="utf-8")
    status = training.call("job_status", {"job_id": job_id}).structured_content
    assert status["state"] == "failed" and status["result"] is None
    assert status["partial_result"] == {"model_path": "m.pth"}
