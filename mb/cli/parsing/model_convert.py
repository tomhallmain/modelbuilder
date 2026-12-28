"""Argument parser for ``mb convert`` (model format conversion)."""

from __future__ import annotations

from pathlib import Path

from mb.cli.parsing.common import add_allow_unsafe_load_argument, add_job_dir_argument
from mb.models.types import ConversionTargetFormat, FrameworkType, OnnxQuantizationMode
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.translations import _


def register(subparsers) -> None:
    convert_model_parser = subparsers.add_parser(
        ModelBuilderTaskType.CONVERT.value,
        help=_("Convert model between formats"),
        description=_(
            "Convert a trained model between different formats. "
            "Supports PyTorch -> ONNX, PyTorch -> SafeTensors, and Keras -> ONNX."
        ),
    )
    convert_model_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help=_("Input model file"),
    )
    convert_model_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=_("Output model file"),
    )
    convert_model_parser.add_argument(
        "--framework",
        choices=[f.value for f in FrameworkType],
        help=_("Source framework (auto-detected if not specified)"),
    )
    convert_model_parser.add_argument(
        "--target",
        choices=[f.value for f in ConversionTargetFormat],
        required=True,
        help=_("Target format (onnx or safetensors)"),
    )
    convert_model_parser.add_argument(
        "--architecture",
        help=_("Model architecture (required for PyTorch -> ONNX conversion, e.g., 'resnet34')"),
    )
    convert_model_parser.add_argument(
        "--num-classes",
        type=int,
        help=_("Number of output classes (required for PyTorch -> ONNX conversion)"),
    )
    convert_model_parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help=_(
            "Input image size for ONNX conversion (default: the architecture's native size "
            "for fixed-resolution backbones such as siglip2_*, else 224)"
        ),
    )
    convert_model_parser.add_argument(
        "--class-names",
        nargs="+",
        help=_(
            "Class names in output-index order, recorded in the ONNX file's metadata so "
            "consumers do not have to be told the label order separately"
        ),
    )
    convert_model_parser.add_argument(
        "--quantize",
        nargs="+",
        choices=[m.value for m in OnnxQuantizationMode],
        help=_(
            "Also write quantized ONNX variants alongside the output (e.g. --quantize fp16 int8). "
            "Smaller and faster at some cost in accuracy — score them before deploying."
        ),
    )
    add_allow_unsafe_load_argument(convert_model_parser)
    add_job_dir_argument(convert_model_parser)
