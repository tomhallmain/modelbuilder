"""Shared argparse choices and options for CLI parsers."""

import argparse
from pathlib import Path

from mb.models.types import ModelType
from mb.utils.torch_loading import ALLOW_UNSAFE_LOAD_FLAG
from mb.utils.translations import _

MODEL_TYPE_CLI_CHOICES = [m.value for m in ModelType]


def add_json_argument(parser: argparse.ArgumentParser) -> None:
    """Machine-readable output for commands that report a result."""
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help=_("Print the result, or the error, as one JSON document; log messages go to stderr."),
    )


def add_job_dir_argument(parser: argparse.ArgumentParser) -> None:
    """Progress, cancellation and result through a folder, for long-running commands."""
    parser.add_argument(
        "--job-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help=_(
            "Folder for following this run from another program: progress.json is updated while "
            "it runs, result.json is written at the end, and creating a file named 'cancel' "
            "there stops it. Use a new folder for each run."
        ),
    )


def add_allow_unsafe_load_argument(parser: argparse.ArgumentParser) -> None:
    """Opt-out of weights-only loading for commands that open PyTorch files."""
    parser.add_argument(
        ALLOW_UNSAFE_LOAD_FLAG,
        dest="allow_unsafe_load",
        action="store_true",
        help=_(
            "Load PyTorch files that contain more than weights. Such a file can run "
            "arbitrary code when opened; use this only for files whose origin you trust."
        ),
    )
