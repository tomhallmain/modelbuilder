"""Argument parser for ``mb train``."""

from __future__ import annotations

from pathlib import Path

from mb.cli.parsing.common import (
    MODEL_TYPE_CLI_CHOICES,
    add_allow_unsafe_load_argument,
    add_job_dir_argument,
)
from mb.models.generation_architectures import BaseGenerationArchitecture
from mb.models.types import (
    ClassWeightingMode,
    FrameworkType,
    LabelMode,
    MixedPrecisionMode,
    OptimizerType,
    TextBackendType,
)
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.translations import _


def register(subparsers) -> None:
    train_parser = subparsers.add_parser(
        ModelBuilderTaskType.TRAIN.value,
        help=_("Train a model"),
        description=_(
            "Train a machine learning model using the specified framework and architecture. "
            "Supports transfer learning with frozen/unfrozen training phases."
        ),
    )
    train_parser.add_argument(
        "--model-type",
        choices=MODEL_TYPE_CLI_CHOICES,
        default=None,
        help=_("Model type (default: model.default_type from config, else image_classification)"),
    )
    train_parser.add_argument(
        "--framework",
        choices=[f.value for f in FrameworkType],
        help=_("Framework to use (default: from config)"),
    )
    train_parser.add_argument(
        "--architecture",
        help=_(
            "Model architecture (e.g., resnet34). For --model-type image_generation_lora, "
            "this instead names the base image-generation model to fine-tune (a local path or "
            "hub id, e.g. a Stable Diffusion checkpoint)."
        ),
    )
    train_parser.add_argument(
        "--data-dir",
        type=Path,
        help=_(
            "Data directory (default: from config). For --model-type text_classification, "
            "the directory holding dataset.tsv (default: text_classification.data_dir)."
        ),
    )
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        help=_(
            "Output directory for models (default: from config). For --model-type "
            "text_classification, the parent of the run directory (default: "
            "text_classification.runs_dir)."
        ),
    )
    train_parser.add_argument(
        "--frozen-epochs",
        type=int,
        help=_("Number of frozen training epochs (default: from config)"),
    )
    train_parser.add_argument(
        "--unfrozen-epochs",
        type=int,
        help=_("Number of unfrozen training epochs (default: from config)"),
    )
    train_parser.add_argument(
        "--frozen-lr",
        type=float,
        help=_("Learning rate for frozen phase (default: from config)"),
    )
    train_parser.add_argument(
        "--unfrozen-lr-max",
        type=float,
        help=_("Maximum learning rate for unfrozen phase (default: from config)"),
    )
    train_parser.add_argument(
        "--unfrozen-lr-min",
        type=float,
        help=_("Minimum learning rate for unfrozen phase (default: from config)"),
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        help=_(
            "Batch size (default: from config or auto-detect). For --model-type "
            "text_classification, overrides text_classification.optim.batch_size."
        ),
    )
    train_parser.add_argument(
        "--image-size",
        type=int,
        help=_(
            "Image size (default: 224). For --model-type image_generation_lora, this is the "
            "training resolution instead (default: 512)."
        ),
    )
    train_parser.add_argument(
        "--num-workers",
        type=int,
        help=_("Number of data loading workers (default: from config)"),
    )
    train_parser.add_argument(
        "--label-mode",
        choices=[m.value for m in LabelMode],
        help=_(
            "Whether an image carries one class or several (image_classification only; "
            "default: from config, which ships as single_label). multi_label reads "
            "label_schema.json and labels.jsonl beside the dataset and trains independent "
            "per-label sigmoids. PyTorch only."
        ),
    )
    train_parser.add_argument(
        "--allow-resolution-mismatch",
        action="store_true",
        help=_(
            "Train at --image-size even when the architecture expects a different one. "
            "Only affects backbones with a fixed input resolution (e.g. siglip2_*), where "
            "a mismatch means the pretrained position embeddings no longer line up."
        ),
    )
    train_parser.add_argument(
        "--class-weighting",
        choices=[m.value for m in ClassWeightingMode],
        help=_(
            "Compensate an imbalanced training set (image_classification only; default: from "
            "config). inverse_frequency weights the training loss per class; "
            "logit_adjustment adds the log class frequencies to the logits in the training "
            "loss (PyTorch single-label only). Validation loss stays unweighted so it "
            "remains comparable across settings."
        ),
    )
    train_parser.add_argument(
        "--class-weight-max",
        type=float,
        help=_(
            "Ceiling on any single class weight (--class-weighting inverse_frequency only; "
            "default: from config)"
        ),
    )
    train_parser.add_argument(
        "--optimizer",
        choices=[o.value for o in OptimizerType],
        help=_("Optimizer (PyTorch image_classification only; default: from config, adam)"),
    )
    train_parser.add_argument(
        "--weight-decay",
        type=float,
        help=_(
            "Weight decay, not applied to biases or normalization scales (PyTorch "
            "image_classification only; default: from config, 0)"
        ),
    )
    train_parser.add_argument(
        "--layer-decay",
        type=float,
        help=_(
            "Layer-wise learning-rate decay in (0, 1] for the fine-tuning phase; 1 disables. "
            "Affects plain transformer encoders such as siglip2_* and vit_* only (default: "
            "from config, 1)"
        ),
    )
    train_parser.add_argument(
        "--grad-accum-steps",
        type=int,
        help=_(
            "Batches per optimizer step; the effective batch size is --batch-size times this "
            "(PyTorch image_classification only; default: from config, 1)"
        ),
    )
    train_parser.add_argument(
        "--mixed-precision",
        choices=[m.value for m in MixedPrecisionMode],
        help=_(
            "Autocast precision (PyTorch image_classification only; default: from config, "
            "none). fp16 needs CUDA; bf16 needs a GPU that supports it."
        ),
    )
    train_parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=None,
        help=_(
            "Recompute activations during the backward pass to reduce memory (Hugging Face "
            "backbones only)"
        ),
    )
    train_parser.add_argument(
        "--restore-best",
        action="store_true",
        default=None,
        help=_(
            "Use the best-validating epoch's weights as the final model instead of the last "
            "epoch's (PyTorch image_classification only)"
        ),
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        help=_(
            "Random seed. Consumed by --model-type image_generation_lora (reproducible LoRA "
            "weight init and noise sampling) and text_classification (overrides "
            "text_classification.seed)."
        ),
    )
    train_parser.add_argument(
        "--lora-rank",
        type=int,
        help=_("LoRA adapter rank (--model-type image_generation_lora only; default: 16)"),
    )
    train_parser.add_argument(
        "--lora-alpha",
        type=int,
        help=_(
            "LoRA adapter alpha scaling (--model-type image_generation_lora only; "
            "default: same as --lora-rank)"
        ),
    )
    train_parser.add_argument(
        "--learning-rate",
        type=float,
        help=_(
            "Learning rate for the LoRA adapter parameters (--model-type "
            "image_generation_lora; default: 1e-4), or text_classification.optim.lr "
            "(--model-type text_classification). Unrelated to --frozen-lr/"
            "--unfrozen-lr-* (image_classification only)."
        ),
    )
    train_parser.add_argument(
        "--max-train-steps",
        type=int,
        help=_(
            "Total optimizer steps to train (--model-type image_generation_lora only; "
            "default: 1000). LoRA training here is step-based, not epoch-based."
        ),
    )
    train_parser.add_argument(
        "--base-model-architecture",
        choices=[a.value for a in BaseGenerationArchitecture],
        default=None,
        help=_(
            "--model-type image_generation_lora only: the base model's architecture "
            "(different architectures load different components and LoRA target layers). "
            "Auto-detected from a local checkpoint's model_index.json when omitted; required "
            "when --architecture is a hub id rather than a local path, since that can't be "
            "auto-detected without a network call. flux (recommended default), chroma, and "
            "stable_diffusion_1x are implemented today — stable_diffusion_xl, "
            "stable_diffusion_3, and z_image_turbo are recognized but not yet supported."
        ),
    )
    train_parser.add_argument(
        "--text-backend",
        choices=[b.value for b in TextBackendType],
        default=None,
        help=_(
            "--model-type text_classification only: model family (default: "
            "text_classification.backend)"
        ),
    )
    train_parser.add_argument(
        "--text-model-id",
        type=str,
        default=None,
        help=_(
            "--model-type text_classification only: Hugging Face id or local path of the "
            "model within the family (default: text_classification.model_id, else the "
            "backend's default)"
        ),
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=_(
            "--model-type text_classification only: maximum training epochs (default: "
            "text_classification.optim.epochs, else the backend's default)"
        ),
    )
    train_parser.add_argument(
        "--resume-from",
        type=Path,
        help=_("Path to checkpoint to resume training from"),
    )
    train_parser.add_argument(
        "--run-id",
        type=str,
        help=_("Run ID of unified snapshot to update (auto-detects latest if not provided)"),
    )
    train_parser.add_argument(
        "--skip-snapshot-update",
        action="store_true",
        help=_("Skip updating the unified snapshot with training data"),
    )
    train_parser.add_argument(
        "--train-args-json",
        type=Path,
        metavar="PATH",
        help=_(
            "Load TrainingRunArgs from JSON (see mb.training.run_args); other train flags are ignored"
        ),
    )
    add_allow_unsafe_load_argument(train_parser)
    add_job_dir_argument(train_parser)
