"""``mb mcp`` before the server starts; needs no SDK."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import mb.cli as cli
from mb.cli import create_parser, main


def test_root_is_required_and_repeatable() -> None:
    with pytest.raises(SystemExit):
        create_parser().parse_args(["mcp"])
    args = create_parser().parse_args(["mcp", "--root", "a", "--root", "b"])
    assert args.roots == [Path("a"), Path("b")]
    assert not args.allow_write
    assert not args.allow_train
    args = create_parser().parse_args(["mcp", "--root", "a", "--allow-write"])
    assert args.allow_write and not args.allow_train
    args = create_parser().parse_args(["mcp", "--root", "a", "--allow-train"])
    assert args.allow_train and not args.allow_write


def test_missing_root_is_refused(tmp_path: Path) -> None:
    assert main(["mcp", "--root", str(tmp_path / "missing")]) == 1


def test_missing_sdk_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "mb.mcp_server.server", None)
    assert main(["mcp", "--root", str(tmp_path)]) == 1


def test_compiled_build_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "IS_BUILD", True)
    assert main(["mcp", "--root", str(tmp_path)]) == 1
