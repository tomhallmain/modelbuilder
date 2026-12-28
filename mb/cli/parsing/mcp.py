"""Argument parser for ``mb mcp``."""

from __future__ import annotations

from pathlib import Path

from mb.utils.translations import _

MCP_COMMAND = "mcp"


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        MCP_COMMAND,
        help=_("Serve model and dataset inspection to an MCP client over stdio"),
        description=_(
            "Runs an MCP server on stdin/stdout, meant to be started by an MCP client. It can "
            "inspect and evaluate models and datasets inside the --root folders, and with "
            "--allow-write also change datasets and write model files there. --allow-train adds "
            "training. Needs the 'mcp' extra."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        action="append",
        required=True,
        dest="roots",
        metavar="PATH",
        help=_("Folder the server may access; repeat for several"),
    )
    parser.add_argument(
        "--allow-write",
        action="store_true",
        help=_(
            "Also offer the tools that prepare datasets (including deleting duplicate and very "
            "small images), convert and export models, and score texts"
        ),
    )
    parser.add_argument(
        "--allow-train",
        action="store_true",
        help=_(
            "Also offer the training tool, which can occupy the GPU for hours and download "
            "pretrained models"
        ),
    )
