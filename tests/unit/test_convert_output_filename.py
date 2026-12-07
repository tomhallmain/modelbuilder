"""Naming for CONVERTED outputs: stem + path-hash affix (see :mod:`mb.utils.utils`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mb.utils import utils as utils_module
from mb.utils.utils import (
    assign_still_convert_output_basenames,
    basename_fits_path_limits,
    convert_output_filename,
    convert_output_jpeg_filename,
    plain_still_jpeg_basename,
    resolve_output_basename,
    windows_long_path,
)

# Usable characters in a Windows path without the ``\\?\`` prefix (MAX_PATH 260 minus the NUL).
_WIN_USABLE_PATH = 259


def test_convert_output_jpeg_filename_format(tmp_path: Path) -> None:
    p = tmp_path / "cls" / "photo.png"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    name = convert_output_jpeg_filename(p)
    assert name.endswith(".jpg")
    assert name.startswith("photo_")
    assert len(name) == len("photo_") + 8 + len(".jpg")


def test_convert_output_jpeg_filename_matches_convert_output_filename_jpg(tmp_path: Path) -> None:
    p = tmp_path / "cls" / "photo.png"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    assert convert_output_jpeg_filename(p) == convert_output_filename(p, output_suffix=".jpg")


def test_convert_output_jpeg_filename_differs_for_same_stem_different_paths(tmp_path: Path) -> None:
    a = tmp_path / "c1" / "x.png"
    b = tmp_path / "c2" / "x.png"
    a.parent.mkdir(parents=True)
    b.parent.mkdir(parents=True)
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    assert convert_output_jpeg_filename(a) != convert_output_jpeg_filename(b)


def test_convert_output_jpeg_filename_respects_single_component_length(tmp_path: Path) -> None:
    # Windows rejects a single path component >255 chars; use max legal stem for .png (251 chars).
    long_stem = "a" * 251
    # Not created on disk: the name is derived from the path string alone, and under the
    # pytest temp dir the full path exceeds Windows' 260-character MAX_PATH, so writing it
    # fails unless long paths are enabled on the machine.
    p = tmp_path / f"{long_stem}.png"
    name = convert_output_jpeg_filename(p)
    assert name.endswith(".jpg")
    assert len(name) <= 255


def test_convert_output_filename_custom_suffix(tmp_path: Path) -> None:
    p = tmp_path / "cls" / "photo.png"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    assert convert_output_filename(p, output_suffix=".webp").endswith(".webp")
    assert convert_output_filename(p, output_suffix="png").endswith(".png")


def test_plain_still_jpeg_basename() -> None:
    assert plain_still_jpeg_basename("photo") == "photo.jpg"


def test_assign_still_single_source_plain_stem(tmp_path: Path) -> None:
    p = tmp_path / "cls" / "photo.png"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    out = tmp_path / "cls" / "CONVERTED"
    m = assign_still_convert_output_basenames([p], output_dir=out)
    assert m[p] == "photo.jpg"


def test_assign_still_same_stem_jpeg_gets_plain_png_gets_hash(tmp_path: Path) -> None:
    d = tmp_path / "cls"
    d.mkdir(parents=True)
    j = d / "x.jpg"
    p = d / "x.png"
    j.write_bytes(b"a")
    p.write_bytes(b"b")
    out = tmp_path / "cls" / "CONVERTED"
    m = assign_still_convert_output_basenames([p, j], output_dir=out)
    assert m[j] == "x.jpg"
    assert m[p] == convert_output_jpeg_filename(p, output_dir=out)
    assert m[p] != "x.jpg"


def _dir_of_resolved_length(root: Path, length: int) -> Path:
    """A (not created) directory under *root* whose resolved path is exactly *length* characters."""
    d = root.resolve()
    while len(str(d)) < length:
        remaining = length - len(str(d)) - 1  # one separator per added component
        # Steps of 100 while far off leave a remainder of at least 100 for the final component.
        d = d / ("d" * (remaining if remaining <= 200 else 100))
    assert len(str(d)) == length
    return d


@pytest.fixture
def as_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utils_module.sys, "platform", "win32")


def test_basename_fits_path_limits_rejects_overlong_component() -> None:
    # No directories, so only the component limit applies (on Windows too).
    assert basename_fits_path_limits("a" * 255, [])
    assert not basename_fits_path_limits("a" * 256, [])


def test_basename_fits_path_limits_checks_full_path_on_windows(tmp_path: Path, as_windows: None) -> None:
    name = "photo.jpg"
    at_limit = _dir_of_resolved_length(tmp_path, _WIN_USABLE_PATH - 1 - len(name))
    over_limit = _dir_of_resolved_length(tmp_path, _WIN_USABLE_PATH - len(name))
    assert basename_fits_path_limits(name, [at_limit])
    assert not basename_fits_path_limits(name, [over_limit])
    assert not basename_fits_path_limits(name, [at_limit, over_limit])


def test_resolve_output_basename_keeps_preferred_when_it_fits(tmp_path: Path, as_windows: None) -> None:
    src = tmp_path / "cls" / "photo.png"
    assert resolve_output_basename("photo.jpg", src, output_dir=tmp_path / "out") == "photo.jpg"


def test_assign_still_plain_name_too_long_for_max_path_falls_back_to_shortened_hash_name(
    tmp_path: Path, as_windows: None
) -> None:
    stem = "x" * 40
    src = tmp_path / "cls" / f"{stem}.png"
    plain = f"{stem}.jpg"
    # The plain name overshoots MAX_PATH by 5 characters; a shortened hash name still fits.
    out = _dir_of_resolved_length(tmp_path, _WIN_USABLE_PATH - 1 - len(plain) + 5)

    name = assign_still_convert_output_basenames([src], output_dir=out)[src]

    assert name != plain
    assert name == convert_output_jpeg_filename(src, output_dir=out)
    assert name.startswith("x") and name.endswith(".jpg")
    assert len(str(out / name)) <= _WIN_USABLE_PATH
    # Deterministic, so a rerun of convert finds this output and skips it.
    assert assign_still_convert_output_basenames([src], output_dir=out)[src] == name


def test_assign_still_plain_name_kept_off_windows_regardless_of_path_length(tmp_path: Path) -> None:
    if utils_module.sys.platform == "win32":
        pytest.skip("checks the non-Windows behavior")
    src = tmp_path / "cls" / "photo.png"
    out = _dir_of_resolved_length(tmp_path, 400)
    assert assign_still_convert_output_basenames([src], output_dir=out)[src] == "photo.jpg"


@pytest.mark.skipif(utils_module.sys.platform == "win32", reason="checks the non-Windows behavior")
def test_windows_long_path_unchanged_off_windows(tmp_path: Path) -> None:
    long = tmp_path / ("d" * 200) / ("f" * 200 + ".png")
    assert windows_long_path(long) == long


@pytest.mark.skipif(utils_module.sys.platform != "win32", reason="needs real Windows path handling")
def test_windows_long_path_leaves_short_paths_unchanged(tmp_path: Path) -> None:
    short = tmp_path / "photo.png"
    assert windows_long_path(short) == short


@pytest.mark.skipif(utils_module.sys.platform != "win32", reason="needs real Windows path handling")
def test_windows_long_path_allows_io_beyond_max_path(tmp_path: Path) -> None:
    long = tmp_path / ("d" * 150) / ("f" * 150 + ".png")
    assert len(str(long.resolve())) > _WIN_USABLE_PATH

    io_path = windows_long_path(long)
    assert str(io_path).startswith("\\\\?\\")
    io_path.parent.mkdir(parents=True)
    io_path.write_bytes(b"payload")

    assert io_path.is_file()
    assert io_path.read_bytes() == b"payload"
