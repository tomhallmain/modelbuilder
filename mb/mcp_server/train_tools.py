"""
The training tool, offered with ``--allow-train``.

Each model type has its own settings, so a setting that would have no effect is refused.
Settings left out come from the pipeline config; paths and model names never do.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from mb.mcp_server.common import (
    JOB_NOTE,
    PYTORCH_SUFFIXES,
    Architecture,
    BatchSize,
    ImageSize,
    model_source,
    options,
    summary,
    tool_call,
)
from mb.mcp_server.jobs import JobStore
from mb.mcp_server.paths import PathNotAllowed, PathPolicy
from mb.mcp_server.results import JobSummary
from mb.models.generation_architectures import BaseGenerationArchitecture, get_descriptor
from mb.models.types import (
    ClassWeightingMode,
    FrameworkType,
    LabelMode,
    MixedPrecisionMode,
    OptimizerType,
    TextBackendType,
)
from mb.utils.constants import ModelBuilderTaskType

_TRAIN_JOB = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)

Epochs = Annotated[int, Field(ge=0, le=10_000)]
Rate = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Workers = Annotated[
    Optional[Annotated[int, Field(ge=0, le=128)]],
    Field(description="Data loading processes per loader; lower it if memory runs out."),
]
Seed = Optional[Annotated[int, Field(ge=0, le=2**32 - 1)]]


# Docstrings and descriptions of the settings are part of the tool's schema. Fields are named
# like the options of ``mb train``, except where a tool function maps them itself.
class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageClassifierSettings(_Settings):
    """
    An image classifier (PyTorch) on a dataset with train/ and test/ folders. First only the
    new output layer is trained (frozen), then the whole network (unfrozen).
    """

    model_type: Literal["image_classification"]
    architecture: Architecture
    frozen_epochs: Optional[Epochs] = None
    unfrozen_epochs: Optional[Epochs] = None
    frozen_lr: Optional[Rate] = None
    unfrozen_lr_max: Optional[Rate] = None
    unfrozen_lr_min: Optional[Rate] = None
    batch_size: Optional[BatchSize] = None
    grad_accum_steps: Optional[Annotated[int, Field(ge=1)]] = None
    image_size: ImageSize = None
    allow_resolution_mismatch: Annotated[
        bool, Field(description="Accept an image_size the architecture was not made for.")
    ] = False
    num_workers: Workers = None
    label_mode: Annotated[
        Optional[LabelMode],
        Field(description="multi_label needs label_schema.json in data_dir."),
    ] = None
    class_weighting: Annotated[
        Optional[ClassWeightingMode], Field(description="Compensates unequal class sizes.")
    ] = None
    class_weight_max: Optional[Rate] = None
    optimizer: Optional[OptimizerType] = None
    weight_decay: Optional[Annotated[float, Field(ge=0, allow_inf_nan=False)]] = None
    layer_decay: Annotated[
        Optional[Annotated[float, Field(gt=0, le=1)]],
        Field(description="Smaller learning rates for earlier layers; transformers only."),
    ] = None
    mixed_precision: Optional[MixedPrecisionMode] = None
    gradient_checkpointing: Annotated[
        bool, Field(description="Less memory, more time; Hugging Face architectures only.")
    ] = False
    restore_best: Annotated[
        bool, Field(description="Keep the weights of the best epoch, not of the last one.")
    ] = False
    resume_from: Annotated[
        Optional[str],
        Field(description="Absolute path of a checkpoint_epoch_N.pth to continue from."),
    ] = None


class TextClassifierSettings(_Settings):
    """A binary classifier for short texts, on a folder that text_verify accepts."""

    model_type: Literal["text_classification"]
    backend: TextBackendType = TextBackendType.CHAR_NGRAM_LINEAR
    model_id: Annotated[
        Optional[str],
        Field(
            description="Pretrained model for embedding_probe (such as "
            "Qwen/Qwen3-Embedding-0.6B) or encoder_finetune (such as "
            "answerdotai/ModernBERT-base): a Hugging Face name, or the absolute path of a "
            "folder. Required for both; char_ngram_linear uses none."
        ),
    ] = None
    epochs: Optional[Annotated[int, Field(ge=1, le=10_000)]] = None
    learning_rate: Optional[Rate] = None
    batch_size: Optional[Annotated[int, Field(ge=1)]] = None
    seed: Seed = None


class ImageLoraSettings(_Settings):
    """
    A LoRA adapter for an image generation model, on a folder of .jpg images with captions as
    data_create_dataset writes it for image_generation_lora.
    """

    model_type: Literal["image_generation_lora"]
    base_model: Annotated[
        str,
        Field(description="Model to adapt: a Hugging Face name, or the absolute path of a folder."),
    ]
    base_model_architecture: Annotated[
        BaseGenerationArchitecture,
        Field(description="Implemented are flux, chroma and stable_diffusion_1x."),
    ]
    lora_rank: Optional[Annotated[int, Field(ge=1, le=1024)]] = None
    lora_alpha: Optional[Annotated[int, Field(ge=1)]] = None
    learning_rate: Optional[Rate] = None
    max_train_steps: Optional[Annotated[int, Field(ge=1)]] = None
    batch_size: Optional[BatchSize] = None
    image_size: Annotated[
        Optional[Annotated[int, Field(ge=64, le=4096)]],
        Field(description="Training resolution; default: 512."),
    ] = None
    num_workers: Workers = None
    seed: Seed = None


Settings = Annotated[
    Union[ImageClassifierSettings, TextClassifierSettings, ImageLoraSettings],
    Field(
        discriminator="model_type",
        description="What to train. Values left out come from the pipeline config.",
    ),
]


def _field_options(settings: _Settings, *leave_out: str) -> List[str]:
    """The options for *settings*, whose fields are named like them."""
    out = []
    for name, value in settings.model_dump(exclude={"model_type", *leave_out}).items():
        if isinstance(value, bool):
            out += [f"--{name.replace('_', '-')}"] if value else []
        else:
            out += options(**{name: value})
    return out


def _image_classifier(
    policy: PathPolicy, settings: ImageClassifierSettings, data: Path, output: Path
) -> Tuple[List[str], List[Path]]:
    if any(output.is_relative_to(data / split) for split in ("train", "test")):
        raise PathNotAllowed("output_dir must lie outside the train and test folders.")
    checkpoint = (
        policy.file(settings.resume_from, PYTORCH_SUFFIXES)
        if settings.resume_from is not None
        else None
    )
    argv = [
        *_field_options(settings, "resume_from"),
        *options(framework=FrameworkType.PYTORCH, resume_from=checkpoint),
        # The snapshot lies in the dataset and names further paths.
        "--skip-snapshot-update",
    ]
    return argv, [checkpoint] if checkpoint is not None else []


def _text_classifier(
    policy: PathPolicy, settings: TextClassifierSettings
) -> Tuple[List[str], List[Path]]:
    pretrained = settings.backend != TextBackendType.CHAR_NGRAM_LINEAR
    if pretrained != (settings.model_id is not None):
        raise ToolError(
            f"{settings.backend.value} {'needs a' if pretrained else 'uses no'} model_id."
        )
    source, paths = (
        model_source(policy, settings.model_id) if settings.model_id is not None else (None, [])
    )
    argv = [
        *_field_options(settings, "backend", "model_id"),
        *options(text_backend=settings.backend, text_model_id=source),
    ]
    return argv, paths


def _image_lora(policy: PathPolicy, settings: ImageLoraSettings) -> Tuple[List[str], List[Path]]:
    if not get_descriptor(settings.base_model_architecture).implemented:
        raise ToolError(f"Not implemented: {settings.base_model_architecture.value}")
    source, paths = model_source(policy, settings.base_model)
    argv = [
        *_field_options(settings, "base_model"),
        *options(framework=FrameworkType.PYTORCH, architecture=source),
    ]
    return argv, paths


def add_train_tools(server: MCPServer, policy: PathPolicy, jobs: JobStore) -> None:
    @server.tool(annotations=_TRAIN_JOB, description=(
        "Train a model. This can take hours and use the whole GPU. Pretrained weights that are "
        "not on this computer are downloaded. The dataset stays unchanged. Text classifiers go "
        "to a new subfolder of output_dir; the other types write into output_dir itself, so use "
        "one folder per run. If a job fails or is cancelled, partial_result in job_status names "
        "a finished model or the last checkpoint, with which resume_from continues an image "
        f"classifier. {JOB_NOTE}"
    ))
    def train(
        settings: Settings,
        data_dir: Annotated[str, Field(description="Absolute path of the dataset.")],
        output_dir: Annotated[str, Field(description="Absolute path of the folder to write to.")],
        overwrite: Annotated[
            bool,
            Field(
                description="Write into an output_dir that is not empty, replacing the model, "
                "checkpoints and metrics in it. Also needed to resume in the same folder. "
                "Without effect for text classifiers."
            ),
        ] = False,
    ) -> JobSummary:
        arguments: Dict[str, Any] = {
            "settings": settings.model_dump(mode="json", exclude_none=True),
            "data_dir": data_dir,
            "output_dir": output_dir,
            "overwrite": overwrite,
        }
        with tool_call("train", **arguments):
            data = policy.directory(data_dir)
            keep: List[Path] = []
            if isinstance(settings, TextClassifierSettings):
                output = policy.resolve(output_dir)
                argv, paths = _text_classifier(policy, settings)
            else:
                output = policy.output_directory(output_dir, overwrite=overwrite)
                keep = [] if overwrite else [output]
                if isinstance(settings, ImageClassifierSettings):
                    argv, paths = _image_classifier(policy, settings, data, output)
                else:
                    argv, paths = _image_lora(policy, settings)
            command = [
                ModelBuilderTaskType.TRAIN.value,
                *options(model_type=settings.model_type, data_dir=data, output_dir=output),
                *argv,
            ]
            return summary(
                jobs.create("train", arguments, command, [data, output, *paths], keep=keep)
            )
