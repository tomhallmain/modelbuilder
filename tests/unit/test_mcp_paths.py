"""Path limits of the MCP server."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mb.mcp_server.paths import PathNotAllowed, PathPolicy


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    root, outside = tmp_path / "root", tmp_path / "root_other"
    for folder in (root / "runs" / "a", root / "runs" / "b", outside):
        folder.mkdir(parents=True)
    (root / "m.pth").write_bytes(b"")
    (outside / "m.pth").write_bytes(b"")
    return root, outside


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("symlinks are not available")


def test_paths_inside_are_accepted(folders) -> None:
    root, _outside = folders
    policy = PathPolicy([root])
    assert policy.file(str(root / "m.pth"), (".pth",)) == (root / "m.pth").resolve()
    assert policy.directory(str(root)) == root.resolve()
    assert policy.resolve(str(root / "new" / "x")) == root.resolve() / "new" / "x"


def test_paths_outside_are_refused(folders) -> None:
    root, outside = folders
    policy = PathPolicy([root])
    for raw in (
        str(outside / "m.pth"),
        str(root / ".." / outside.name / "m.pth"),
        "m.pth",
        os.path.join(".", "m.pth"),
        "",
        str(root / "a\0b"),
    ):
        with pytest.raises(PathNotAllowed):
            policy.resolve(raw)


def test_symlink_leading_outside_is_refused(folders) -> None:
    root, outside = folders
    _link(root / "link", outside)
    policy = PathPolicy([root])
    with pytest.raises(PathNotAllowed):
        policy.file(str(root / "link" / "m.pth"))
    with pytest.raises(PathNotAllowed):
        policy.directories(str(root / "l*"))


def test_wildcards(folders) -> None:
    root, outside = folders
    policy = PathPolicy([root])
    found = policy.directories(str(root / "runs" / "*"))
    assert [p.name for p in found] == ["a", "b"]
    assert policy.directories(str(root / "none*")) == []
    with pytest.raises(PathNotAllowed):
        policy.directories(str(root / ".." / f"{outside.name[:-1]}*"))


def test_file_type_and_existence(folders) -> None:
    root, _outside = folders
    policy = PathPolicy([root])
    with pytest.raises(PathNotAllowed):
        policy.file(str(root / "m.pth"), (".onnx",))
    with pytest.raises(PathNotAllowed):
        policy.file(str(root / "missing.pth"))
    with pytest.raises(PathNotAllowed):
        policy.directory(str(root / "m.pth"))
