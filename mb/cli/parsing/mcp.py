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
            "inspect and evaluate models and datasets inside the --root folders. Needs the "
            "'mcp' extra."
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
