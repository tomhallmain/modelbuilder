"""
Tools that change datasets or write model files, offered with ``--allow-write``.

Every path a command would otherwise take from the pipeline config is passed explicitly, so
that it has been checked against the server's folders.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from typing import Annotated, Dict, List, Literal, Optional

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from mb.conversion.quantize import quantized_output_path
from mb.evaluate.classification.text_evaluation import (
    EXTRA_REPORTS_FILE,
    METRICS_FILE,
    MODEL_CARD_FILE,
    MODEL_DIR,
    PREDICTIONS_FILE,
    REVIEW_QUEUE_FILE,
    THRESHOLDS_FILE,
    UNLABELED_SCORES_FILE,
)
from mb.evaluate.classification.text_predict_script import PREDICT_SCRIPT_FILE
from mb.export.bundle import ARCHITECTURE_FILE, MANIFEST_FILE, WEIGHTS_FILE
from mb.mcp_server.common import (
    JOB_NOTE,
    PYTORCH_SUFFIXES,
    START_JOB,
    Architecture,
    Device,
    ImageSize,
    ModelPath,
    name_list,
    options,
    summary,
    tool_call,
)
from mb.mcp_server.jobs import JobStore
from mb.mcp_server.paths import PathNotAllowed, PathPolicy
from mb.mcp_server.results import JobSummary
from mb.models.text_backends.base import BACKEND_META_FILE
from mb.models.types import (
    ConversionTargetFormat,
    ExportSubcommand,
    FrameworkType,
    ModelBuildStepCommand,
    ModelType,
    OnnxQuantizationMode,
    TextBackendType,
    TextSubcommand,
)
from mb.utils.constants import ModelBuilderTaskType

_DESTRUCTIVE_JOB = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, open_world_hint=False
)
# Text runs of the embedding_probe backend load their embedding model from the Hugging Face hub.
_DESTRUCTIVE_ONLINE_JOB = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, open_world_hint=True
)

_TEXT_REPORT_FILES = (
    THRESHOLDS_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    REVIEW_QUEUE_FILE,
    UNLABELED_SCORES_FILE,
    EXTRA_REPORTS_FILE,
    PREDICT_SCRIPT_FILE,
    MODEL_CARD_FILE,
)
_HUB_MODEL_ID = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?")


class ImageDataType(str, Enum):
    """The model types whose image data can be prepared."""

    IMAGE_CLASSIFICATION = ModelType.IMAGE_CLASSIFICATION.value
    IMAGE_GENERATION_LORA = ModelType.IMAGE_GENERATION_LORA.value


RawDataDir = Annotated[
    str, Field(description="Absolute path of the raw data: one subfolder per class.")
]
DataType = Annotated[ImageDataType, Field(description="What the images are meant to train.")]
RunId = Annotated[
    Optional[Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,200}$")]],
    Field(description="run_id of an earlier data_convert, whose snapshot is updated."),
]
Count = Annotated[int, Field(ge=1)]
ClassCount = Annotated[
    int, Field(ge=1, le=1_000_000, description="Number of output classes of the model.")
]
ClassNames = Annotated[
    Optional[Annotated[List[str], Field(min_length=1, max_length=10_000)]],
    Field(description="Class names in output order; one per class."),
]
Overwrite = Annotated[
    bool, Field(description="Replace existing output. Without it, existing output is refused.")
]
RunDir = Annotated[str, Field(description="Absolute path of a text-classification run folder.")]


def add_write_tools(server: MCPServer, policy: PathPolicy, jobs: JobStore) -> None:
    _add_data_tools(server, policy, jobs)
    _add_model_tools(server, policy, jobs)
    _add_text_tools(server, policy, jobs)


def _source_subfolder(policy: PathPolicy, source: Path, name: str) -> Path:
    """The folder *name* below *source*. The command reuses the name below its target folder."""
    relative = Path(name)
    if relative.anchor or ".." in relative.parts:
        raise PathNotAllowed(f"Not a subfolder name: {name!r}")
    return policy.directory(str(source / relative))


def _weight_option(weights: Optional[Dict[str, float]], subdirs: List[str]) -> List[str]:
    if not weights:
        return []
    unknown = sorted(set(weights) - set(subdirs))
    if unknown:
        raise ToolError(f"subdir_weights: not in subdirs: {', '.join(unknown)}")
    if any("," in n or ":" in n for n in weights):
        raise ToolError("subdir_weights: names with ',' or ':' cannot be weighted.")
    return options(subdir_weights=",".join(f"{n}:{w}" for n, w in weights.items()))


def _check_class_names(names: Optional[List[str]], num_classes: Optional[int]) -> None:
    if names and num_classes is not None and len(names) != num_classes:
        raise ToolError(f"{len(names)} class_names given for {num_classes} classes.")


def _text_run(policy: PathPolicy, raw: str) -> Path:
    """A run folder whose model loads from that folder or, by its name, from the hub."""
    run = policy.directory(raw)
    model = policy.directory(str(run / MODEL_DIR))
    meta_file = policy.file(str(model / BACKEND_META_FILE))
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        backend = TextBackendType.try_from(meta.get("backend"))
        model_id = str(meta.get("model_id"))
    except (OSError, ValueError, AttributeError) as e:
        raise PathNotAllowed(f"Cannot read {meta_file}: {e}") from e
    # Anything but a hub name would be opened as a path, which this file could point anywhere.
    if backend == TextBackendType.EMBEDDING_PROBE and not _HUB_MODEL_ID.fullmatch(model_id):
        raise PathNotAllowed(f"The run's embedding model is not a hub model name: {model_id}")
    return run


def _add_data_tools(server: MCPServer, policy: PathPolicy, jobs: JobStore) -> None:
    data = ModelBuilderTaskType.DATA.value

    @server.tool(annotations=START_JOB, description=(
        "Copy randomly chosen images from subfolders of source_dir into a new, timestamped "
        "folder below target_dir, until target_dir holds target_count images. Images already in "
        f"target_dir or rejected_dir are skipped. Keeps a cache file beside target_dir. {JOB_NOTE}"
    ))
    def data_gather(
        source_dir: Annotated[str, Field(description="Absolute path of the image source.")],
        subdirs: Annotated[
            List[str],
            Field(min_length=1, max_length=1000, description="Subfolders of source_dir to use."),
        ],
        target_dir: Annotated[
            str, Field(description="Absolute path of a class folder in the raw data.")
        ],
        target_count: Count,
        rejected_dir: Annotated[
            Optional[str],
            Field(description="Folder of rejected images; default: rejected beside target_dir."),
        ] = None,
        subdir_weights: Annotated[
            Optional[Dict[str, Annotated[float, Field(ge=0, allow_inf_nan=False)]]],
            Field(description="Relative share of each subfolder; default: equal treatment."),
        ] = None,
        data_type: DataType = ImageDataType.IMAGE_CLASSIFICATION,
    ) -> JobSummary:
        arguments = {
            "source_dir": source_dir,
            "subdirs": subdirs,
            "target_dir": target_dir,
            "target_count": target_count,
            "rejected_dir": rejected_dir,
            "subdir_weights": subdir_weights,
            "data_type": data_type.value,
        }
        with tool_call("data_gather", **arguments):
            source, target = policy.directory(source_dir), policy.resolve(target_dir)
            folders = [_source_subfolder(policy, source, name) for name in subdirs]
            # The command writes its cache there.
            raw_data = policy.resolve(str(target.parent))
            rejected = policy.resolve(rejected_dir or str(raw_data / "rejected"))
            argv = [
                data,
                ModelBuildStepCommand.GATHER.value,
                *options(
                    source_dir=source,
                    target_dir=target,
                    target_count=target_count,
                    rejected_dir=rejected,
                    raw_data_dir=raw_data,
                    model_type=data_type,
                ),
                *_weight_option(subdir_weights, subdirs),
                *name_list("subdirs", subdirs),
            ]
            paths = [source, *folders, target, raw_data, rejected]
            return summary(jobs.create("data_gather", arguments, argv, paths))

    @server.tool(annotations=START_JOB, description=(
        "Convert the images of every class folder to JPEG in its CONVERTED subfolder; existing "
        "results are kept. Records a snapshot in raw_data_dir that data_create_dataset needs, "
        f"and returns its run_id. {JOB_NOTE}"
    ))
    def data_convert(
        raw_data_dir: RawDataDir,
        run_id: RunId = None,
        data_type: DataType = ImageDataType.IMAGE_CLASSIFICATION,
    ) -> JobSummary:
        arguments = {
            "raw_data_dir": raw_data_dir,
            "run_id": run_id,
            "data_type": data_type.value,
        }
        with tool_call("data_convert", **arguments):
            raw = policy.directory(raw_data_dir)
            argv = [
                data,
                ModelBuildStepCommand.CONVERT.value,
                *options(raw_data_dir=raw, run_id=run_id, model_type=data_type),
            ]
            return summary(jobs.create("data_convert", arguments, argv, [raw]))

    @server.tool(annotations=_DESTRUCTIVE_JOB, description=(
        "Clean up the CONVERTED and review folders of every class. Permanently deletes images "
        "with a side under 80 px and duplicates within a folder, and moves images with a side "
        "under 250 px to small_images_review. Duplicates across classes are only reported, as "
        "duplicate_groups. With list_only, nothing is deleted or moved, and duplicate_groups "
        f"also has the duplicates within a class. {JOB_NOTE}"
    ))
    def data_deduplicate(
        raw_data_dir: RawDataDir,
        list_only: Annotated[
            bool, Field(description="Only report duplicates in the CONVERTED folders.")
        ] = False,
        run_id: RunId = None,
    ) -> JobSummary:
        arguments = {"raw_data_dir": raw_data_dir, "list_only": list_only, "run_id": run_id}
        with tool_call("data_deduplicate", **arguments):
            raw = policy.directory(raw_data_dir)
            argv = [
                data,
                ModelBuildStepCommand.DEDUPLICATE.value,
                *options(raw_data_dir=raw, run_id=run_id),
                *(["--list-only"] if list_only else []),
            ]
            return summary(jobs.create("data_deduplicate", arguments, argv, [raw]))

    @server.tool(annotations=START_JOB, description=(
        "Enlarge the images below review_dir to at least 300 px on the shorter side, as new "
        "files in its upscaled_small_images subfolder. Repeating it adds the files again. "
        f"{JOB_NOTE}"
    ))
    def data_upscale(
        review_dir: Annotated[
            str,
            Field(description="Absolute path of a folder holding one subfolder of images per class."),
        ],
    ) -> JobSummary:
        arguments = {"review_dir": review_dir}
        with tool_call("data_upscale", **arguments):
            review = policy.directory(review_dir)
            argv = [data, ModelBuildStepCommand.UPSCALE.value, *options(review_dir=review)]
            return summary(jobs.create("data_upscale", arguments, argv, [review]))

    @server.tool(annotations=_DESTRUCTIVE_JOB, description=(
        "Create a dataset from raw data prepared with data_convert: train/ and test/ folders "
        "with one subfolder per class. For image_generation_lora, copy the images directly in "
        "raw_data_dir with their captions instead, without a split; the split options then have "
        "no effect. raw_data_dir stays unchanged. If both folders are on one drive that is not "
        "the system drive, the job fails unless confirm_same_drive is set; ask the user first, "
        f"since the drive could be an external one. {JOB_NOTE}"
    ))
    def data_create_dataset(
        raw_data_dir: RawDataDir,
        data_dir: Annotated[
            str, Field(description="Absolute path of the dataset to write, outside raw_data_dir.")
        ],
        data_type: DataType = ImageDataType.IMAGE_CLASSIFICATION,
        test_per_class: Annotated[
            Optional[Count], Field(description="Test images per class; default: from the config.")
        ] = None,
        test_split_mode: Annotated[
            Optional[Literal["fixed", "dataset-weighted"]],
            Field(
                description="fixed: test_per_class images for each class; dataset-weighted: "
                "adjusted to the class size. Default: from the config."
            ),
        ] = None,
        balance_train: Annotated[
            bool, Field(description="Cut every class to the size of the smallest in train/.")
        ] = False,
        max_train_per_class: Optional[Count] = None,
        seed: Annotated[
            Optional[Annotated[int, Field(ge=0)]], Field(description="Makes the split repeatable.")
        ] = None,
        run_id: RunId = None,
        confirm_same_drive: bool = False,
        overwrite: Annotated[
            bool,
            Field(
                description="Write into a data_dir that is not empty. Its train/ and test/ images "
                "are then mixed with the new ones, and some may be deleted or moved."
            ),
        ] = False,
    ) -> JobSummary:
        arguments = {
            "raw_data_dir": raw_data_dir,
            "data_dir": data_dir,
            "data_type": data_type.value,
            "test_per_class": test_per_class,
            "test_split_mode": test_split_mode,
            "balance_train": balance_train,
            "max_train_per_class": max_train_per_class,
            "seed": seed,
            "run_id": run_id,
            "confirm_same_drive": confirm_same_drive,
            "overwrite": overwrite,
        }
        with tool_call("data_create_dataset", **arguments):
            raw = policy.directory(raw_data_dir)
            [output] = policy.outputs([policy.resolve(data_dir)], overwrite=overwrite)
            if output.is_relative_to(raw):
                raise PathNotAllowed("data_dir must lie outside raw_data_dir.")
            if data_type == ImageDataType.IMAGE_CLASSIFICATION and not policy.contains(raw.parent):
                # The command would go on to look for a snapshot in the parent folder.
                if not any(raw.glob(f"snapshot_{run_id or '*'}.json")):
                    raise PathNotAllowed("No snapshot in raw_data_dir; run data_convert first.")
            argv = [
                data,
                ModelBuildStepCommand.CREATE_DATASET.value,
                *options(
                    raw_data_dir=raw,
                    data_dir=output,
                    model_type=data_type,
                    test_per_class=test_per_class,
                    test_split_mode=test_split_mode,
                    max_train_per_class=max_train_per_class,
                    seed=seed,
                    run_id=run_id,
                ),
                *(["--balance-train"] if balance_train else []),
                *(["--yes"] if confirm_same_drive else []),
            ]
            return summary(
                jobs.create(
                    "data_create_dataset",
                    arguments,
                    argv,
                    [raw, output],
                    keep=[] if overwrite else [output],
                )
            )


def _add_model_tools(server: MCPServer, policy: PathPolicy, jobs: JobStore) -> None:
    @server.tool(annotations=_DESTRUCTIVE_JOB, description=(
        "Convert a PyTorch image classifier to ONNX or SafeTensors. ONNX needs architecture and "
        "num_classes. quantize also writes smaller variants beside the ONNX file, such as "
        f"model.fp16.onnx; evaluate them before use. {JOB_NOTE}"
    ))
    def convert_model(
        model: ModelPath,
        output: Annotated[
            str, Field(description="Absolute path of the file to write (.onnx or .safetensors).")
        ],
        target: ConversionTargetFormat,
        architecture: Optional[Architecture] = None,
        num_classes: Optional[ClassCount] = None,
        class_names: ClassNames = None,
        image_size: ImageSize = None,
        quantize: Annotated[
            Optional[List[OnnxQuantizationMode]], Field(description="Variants to write; ONNX only.")
        ] = None,
        overwrite: Overwrite = False,
    ) -> JobSummary:
        modes = list(dict.fromkeys(quantize or []))
        arguments = {
            "model": model,
            "output": output,
            "target": target.value,
            "architecture": architecture.value if architecture else None,
            "num_classes": num_classes,
            "class_names": class_names,
            "image_size": image_size,
            "quantize": [m.value for m in modes],
            "overwrite": overwrite,
        }
        with tool_call("convert_model", **arguments):
            file = policy.file(model, PYTORCH_SUFFIXES)
            written = [policy.output_file(output, f".{target.value}")]
            if target == ConversionTargetFormat.ONNX:
                if architecture is None or num_classes is None:
                    raise ToolError("ONNX needs architecture and num_classes.")
                # The exporter can put weights into a .data file, at least for a while.
                written.append(written[0].with_name(f"{written[0].name}.data"))
                written.extend(quantized_output_path(written[0], m) for m in modes)
            elif modes:
                raise ToolError("quantize applies to ONNX only.")
            _check_class_names(class_names, num_classes)
            outputs = policy.outputs(written, overwrite=overwrite)
            argv = [
                ModelBuilderTaskType.CONVERT.value,
                *options(
                    input=file,
                    output=outputs[0],
                    # Fixed, so that the file's content never selects the Keras loader.
                    framework=FrameworkType.PYTORCH,
                    target=target,
                    architecture=architecture,
                    num_classes=num_classes,
                    image_size=image_size,
                ),
                *name_list("class_names", class_names),
                *name_list("quantize", [m.value for m in modes]),
            ]
            return summary(
                jobs.create(
                    "convert_model",
                    arguments,
                    argv,
                    [file, *outputs],
                    keep=[] if overwrite else outputs,
                )
            )

    @server.tool(annotations=_DESTRUCTIVE_JOB, description=(
        "Export a PyTorch image classifier as a folder with SafeTensors weights, a manifest "
        "(classes, preprocessing, output format) and a Python file that rebuilds the model. "
        "Class names and a label schema are taken from data_dir if given. "
        f"{JOB_NOTE}"
    ))
    def export_bundle(
        model: ModelPath,
        output_dir: Annotated[str, Field(description="Absolute path of the folder to write to.")],
        architecture: Architecture,
        num_classes: ClassCount,
        class_names: ClassNames = None,
        data_dir: Annotated[
            Optional[str], Field(description="Absolute path of the dataset the model was trained on.")
        ] = None,
        image_size: ImageSize = None,
        overwrite: Overwrite = False,
    ) -> JobSummary:
        arguments = {
            "model": model,
            "output_dir": output_dir,
            "architecture": architecture.value,
            "num_classes": num_classes,
            "class_names": class_names,
            "data_dir": data_dir,
            "image_size": image_size,
            "overwrite": overwrite,
        }
        with tool_call("export_bundle", **arguments):
            file, folder = policy.file(model, PYTORCH_SUFFIXES), policy.resolve(output_dir)
            dataset = policy.directory(data_dir) if data_dir is not None else None
            _check_class_names(class_names, num_classes)
            outputs = policy.outputs(
                [folder / name for name in (WEIGHTS_FILE, MANIFEST_FILE, ARCHITECTURE_FILE)],
                overwrite=overwrite,
            )
            argv = [
                ModelBuilderTaskType.EXPORT.value,
                ExportSubcommand.BUNDLE.value,
                "--no-config-paths",
                *options(
                    input=file,
                    output_dir=folder,
                    architecture=architecture,
                    num_classes=num_classes,
                    data_dir=dataset,
                    image_size=image_size,
                ),
                *name_list("class_names", class_names),
            ]
            paths = [file, folder, *outputs, *([dataset] if dataset is not None else [])]
            return summary(
                jobs.create(
                    "export_bundle", arguments, argv, paths, keep=[] if overwrite else outputs
                )
            )


def _add_text_tools(server: MCPServer, policy: PathPolicy, jobs: JobStore) -> None:
    text = ModelBuilderTaskType.TEXT.value

    @server.tool(annotations=_DESTRUCTIVE_ONLINE_JOB, description=(
        "Evaluate a trained text-classification run again: chooses thresholds, computes metrics "
        "and rewrites the run's reports, predictions, predict.py and model card. The model stays "
        "unchanged. A finished run already has these files, so overwrite is needed. An "
        "embedding_probe run may download its embedding model. "
        f"{JOB_NOTE}"
    ))
    def text_evaluate(
        run: RunDir,
        data_dir: Annotated[
            str, Field(description="Absolute path of the text-classification dataset.")
        ],
        device: Device = None,
        overwrite: Overwrite = False,
    ) -> JobSummary:
        arguments = {"run": run, "data_dir": data_dir, "device": device, "overwrite": overwrite}
        with tool_call("text_evaluate", **arguments):
            folder, dataset = _text_run(policy, run), policy.directory(data_dir)
            outputs = policy.outputs([folder / n for n in _TEXT_REPORT_FILES], overwrite=overwrite)
            argv = [
                text,
                TextSubcommand.EVALUATE.value,
                *options(model=folder, data_dir=dataset, device=device),
            ]
            return summary(
                jobs.create(
                    "text_evaluate",
                    arguments,
                    argv,
                    [folder, dataset, *outputs],
                    keep=[] if overwrite else outputs,
                )
            )

    @server.tool(annotations=_DESTRUCTIVE_ONLINE_JOB, description=(
        "Score every line of a UTF-8 text file with a text-classification run and write term and "
        "score as a TSV file. An embedding_probe run may download its embedding model. "
        f"{JOB_NOTE}"
    ))
    def text_score(
        run: RunDir,
        input: Annotated[str, Field(description="Absolute path of a file with one text per line.")],
        output: Annotated[str, Field(description="Absolute path of the .tsv file to write.")],
        device: Device = None,
        overwrite: Overwrite = False,
    ) -> JobSummary:
        arguments = {
            "run": run,
            "input": input,
            "output": output,
            "device": device,
            "overwrite": overwrite,
        }
        with tool_call("text_score", **arguments):
            folder, source = _text_run(policy, run), policy.file(input)
            [target] = policy.outputs([policy.output_file(output, ".tsv")], overwrite=overwrite)
            if target == source:
                raise PathNotAllowed("output must be a different file than input.")
            argv = [
                text,
                TextSubcommand.SCORE.value,
                *options(model=folder, input=source, output=target, device=device),
            ]
            return summary(
                jobs.create(
                    "text_score",
                    arguments,
                    argv,
                    [folder, source, target],
                    keep=[] if overwrite else [target],
                )
            )
