"""Argument parsers for ``mb evaluate``."""

from __future__ import annotations

from pathlib import Path

from mb.cli.parsing.common import (
    MODEL_TYPE_CLI_CHOICES,
    add_allow_unsafe_load_argument,
    add_job_dir_argument,
    add_json_argument,
)
from mb.models.types import EvaluateSubcommand, FrameworkType, LabelMode, ModelType
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.translations import _


def register(subparsers) -> None:
    evaluate_parser = subparsers.add_parser(
        ModelBuilderTaskType.EVALUATE.value,
        help=_("Evaluate trained models or datasets"),
        description=_(
            "Score a trained classifier on your train/test tree, surface likely labeling mistakes, "
            "or compare two checkpoints on the same data."
        ),
    )
    evaluate_subparsers = evaluate_parser.add_subparsers(
        dest="evaluate_command",
        help=_("Evaluate subcommands"),
        metavar="SUBCOMMAND",
    )

    evaluate_metrics_parser = evaluate_subparsers.add_parser(
        EvaluateSubcommand.METRICS.value,
        help=_("Compute classification metrics on a labeled split"),
        description=_(
            "Accuracy, confusion matrix, and per-class counts on an ImageFolder-style directory "
            "(class-named subfolders of images). PyTorch requires --architecture and a .pth/.pt file."
        ),
    )
    evaluate_metrics_parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help=_("Path to trained model file (.pth / .pt / .h5 / .keras)"),
    )
    evaluate_metrics_parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help=_("ImageFolder root (e.g. .../test with one subfolder per class)"),
    )
    evaluate_metrics_parser.add_argument(
        "--framework",
        choices=[FrameworkType.PYTORCH.value, FrameworkType.KERAS.value],
        default=None,
        help=_("Training framework (default: infer from file extension)"),
    )
    evaluate_metrics_parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        help=_("Model architecture id (required for PyTorch .pth checkpoints, e.g. resnet34)"),
    )
    evaluate_metrics_parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help=_("Override class count (default: infer from directory layout)"),
    )
    evaluate_metrics_parser.add_argument(
        "--model-type",
        choices=MODEL_TYPE_CLI_CHOICES,
        default=ModelType.IMAGE_CLASSIFICATION.value,
        help=_("Pipeline model type (default: image_classification)"),
    )
    evaluate_metrics_parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help=_(
            "Square input size (default: the architecture's native size for fixed-resolution "
            "backbones such as siglip2_*, else 224)"
        ),
    )
    evaluate_metrics_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help=_("Batch size (default: 32)"),
    )
    evaluate_metrics_parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=_("DataLoader workers for PyTorch (default: 0)"),
    )
    evaluate_metrics_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=_("PyTorch device override, e.g. cuda or cpu (default: auto)"),
    )
    evaluate_metrics_parser.add_argument(
        "--label-mode",
        choices=[m.value for m in LabelMode],
        default=LabelMode.get_default().value,
        help=_(
            "How the model's output is interpreted (default: single_label). multi_label "
            "reads label_schema.json beside the dataset and reports per-label metrics "
            "instead of accuracy and a confusion matrix."
        ),
    )
    evaluate_metrics_parser.add_argument(
        "--tune-thresholds",
        action="store_true",
        help=_(
            "--label-mode multi_label only: pick the per-label threshold that maximizes "
            "each label's F1 on this split and write it back to label_schema.json. A "
            "post-hoc calibration step — never run this on the training split."
        ),
    )
    evaluate_metrics_parser.add_argument(
        "--positive-classes",
        nargs="+",
        default=None,
        metavar="CLASS",
        help=_(
            "Also report how often these classes (positive) and all others (negative) are "
            "confused with each other, and how favoring the negative classes would shift that. "
            "Single-label only."
        ),
    )
    evaluate_metrics_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=_("Validate arguments and exit without running inference"),
    )

    evaluate_misclassified_parser = evaluate_subparsers.add_parser(
        EvaluateSubcommand.MISCLASSIFIED.value,
        help=_("List images whose predicted class differs from the folder label"),
        description=_(
            "Compares model predictions to ImageFolder-style on-disk class folders to surface "
            "label noise and borderline samples. Image classification only."
        ),
    )
    evaluate_misclassified_parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help=_("Path to trained model file (.pth / .pt / .h5 / .keras)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help=_("ImageFolder root (e.g. .../test with one subfolder per class)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--framework",
        choices=[FrameworkType.PYTORCH.value, FrameworkType.KERAS.value],
        default=None,
        help=_("Training framework (default: infer from file extension)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        help=_("Model architecture id (required for PyTorch .pth checkpoints, e.g. resnet34)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help=_("Override class count (default: infer from directory layout)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--model-type",
        choices=MODEL_TYPE_CLI_CHOICES,
        default=ModelType.IMAGE_CLASSIFICATION.value,
        help=_("Pipeline model type (default: image_classification)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help=_(
            "Square input size (default: the architecture's native size for fixed-resolution "
            "backbones such as siglip2_*, else 224)"
        ),
    )
    evaluate_misclassified_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help=_("Batch size (default: 32)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=_("DataLoader workers for PyTorch (default: 0)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=_("PyTorch device override, e.g. cuda or cpu (default: auto)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--max-report",
        type=int,
        default=None,
        metavar="N",
        help=_("Cap printed / exported misclassified rows (default: no cap; totals still full)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=_("Optional CSV path (still prints a summary to stdout)"),
    )
    evaluate_misclassified_parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help=_(
            "Snapshot JSON that supplies the CSV's original_path and converted_path columns "
            "(default: the latest snapshot_*.json in the --data-dir folder's parent)"
        ),
    )
    evaluate_misclassified_parser.add_argument(
        "--explain-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=_(
            "Write heatmaps (Grad-CAM) to this new or empty folder, showing which image areas "
            "spoke for the predicted class and for the folder's class; --output then also gets "
            "an explanation_path column. PyTorch ResNets only"
        ),
    )
    evaluate_misclassified_parser.add_argument(
        "--explain-max",
        type=int,
        default=None,
        metavar="N",
        help=_(
            "Most images to write heatmaps for, spread over the classes with the most confident "
            "errors first (default: 200)"
        ),
    )
    evaluate_misclassified_parser.add_argument(
        "--positive-classes",
        nargs="+",
        default=None,
        metavar="CLASS",
        help=_(
            "List only images confused between these classes (positive) and all others "
            "(negative), and report how often that happens"
        ),
    )
    evaluate_misclassified_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=_("Validate arguments and exit without running inference"),
    )

    evaluate_compare_parser = evaluate_subparsers.add_parser(
        EvaluateSubcommand.COMPARE.value,
        help=_("Compare two models on the same labeled split (paired outcomes & disagreements)"),
        description=_(
            "Runs both checkpoints on the same ImageFolder split in lockstep: top-1 accuracy each, "
            "a 2×2-style breakdown (both correct, only A, only B, both wrong vs folder labels), "
            "and how often A and B disagree on the predicted class. PyTorch and Keras supported "
            "when both files use the same framework."
        ),
    )
    evaluate_compare_parser.add_argument(
        "--model-a",
        type=Path,
        required=True,
        help=_("Path to first model file (.pth / .pt / .h5 / .keras)"),
    )
    evaluate_compare_parser.add_argument(
        "--model-b",
        type=Path,
        required=True,
        help=_("Path to second model file (.pth / .pt / .h5 / .keras)"),
    )
    evaluate_compare_parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help=_("ImageFolder root (e.g. .../test with one subfolder per class)"),
    )
    evaluate_compare_parser.add_argument(
        "--framework",
        choices=[FrameworkType.PYTORCH.value, FrameworkType.KERAS.value],
        default=None,
        help=_("Training framework hint for both models (default: infer from each file)"),
    )
    evaluate_compare_parser.add_argument(
        "--framework-b",
        choices=[FrameworkType.PYTORCH.value, FrameworkType.KERAS.value],
        default=None,
        help=_("Optional framework hint for model B only (default: same as --framework)"),
    )
    evaluate_compare_parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        help=_("Model architecture id for PyTorch model A (e.g. resnet34)"),
    )
    evaluate_compare_parser.add_argument(
        "--architecture-b",
        type=str,
        default=None,
        help=_("Architecture for PyTorch model B when it differs from model A (default: --architecture)"),
    )
    evaluate_compare_parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help=_("Override class count (default: infer from directory layout)"),
    )
    evaluate_compare_parser.add_argument(
        "--model-type",
        choices=MODEL_TYPE_CLI_CHOICES,
        default=ModelType.IMAGE_CLASSIFICATION.value,
        help=_("Pipeline model type (default: image_classification)"),
    )
    evaluate_compare_parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help=_(
            "Square input size (default: the architecture's native size for fixed-resolution "
            "backbones such as siglip2_*, else 224)"
        ),
    )
    evaluate_compare_parser.add_argument(
        "--image-size-b",
        type=int,
        default=None,
        help=_(
            "Input size for model B (default: --image-size, or B's native size when B is a "
            "different fixed-resolution architecture)"
        ),
    )
    evaluate_compare_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help=_("Batch size (default: 32)"),
    )
    evaluate_compare_parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=_("DataLoader workers for PyTorch (default: 0)"),
    )
    evaluate_compare_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=_("PyTorch device override, e.g. cuda or cpu (default: auto)"),
    )
    evaluate_compare_parser.add_argument(
        "--max-disagreement-report",
        type=int,
        default=None,
        metavar="N",
        help=_(
            "Cap printed / exported rows where A and B disagree on class (default: no cap; "
            "totals still full)"
        ),
    )
    evaluate_compare_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=_("Optional TSV path for disagreement rows (summary still prints to stdout)"),
    )
    evaluate_compare_parser.add_argument(
        "--positive-classes",
        nargs="+",
        default=None,
        metavar="CLASS",
        help=_(
            "Also report, per model, how often these classes (positive) and all others "
            "(negative) are confused, and list only rows where the models differ on that"
        ),
    )
    evaluate_compare_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=_("Validate arguments and exit without running inference"),
    )
    for sub in (evaluate_metrics_parser, evaluate_misclassified_parser, evaluate_compare_parser):
        add_allow_unsafe_load_argument(sub)
        add_json_argument(sub)
        add_job_dir_argument(sub)
