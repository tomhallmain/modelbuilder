"""Unreadable and truncated files in :class:`ImageFolderDataset`."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("torch")

from mb.models.frameworks.pytorch import data_loader  # noqa: E402
from mb.models.frameworks.pytorch.data_loader import ImageFolderDataset  # noqa: E402
from tests.fixtures.damaged_images import write_truncated_jpeg  # noqa: E402


def _dataset(tmp_path: Path, files: dict) -> ImageFolderDataset:
    """Build ``root/<class>/<name>`` from ``{"class/name": writer}`` and load it."""
    root = tmp_path / "train"
    for rel, write in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path)
    return ImageFolderDataset(root)


def _good(path: Path) -> None:
    Image.new("RGB", (8, 8), (200, 10, 10)).save(path, format="JPEG")


def _junk(path: Path) -> None:
    path.write_bytes(b"not an image")


def test_unreadable_file_is_replaced_by_another_sample_with_that_samples_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path, {"a/good.jpg": _good, "b/junk.jpg": _junk})
    junk_idx = next(i for i, (p, _) in enumerate(ds.samples) if p.name == "junk.jpg")
    good_idx = 1 - junk_idx
    monkeypatch.setattr(data_loader.random, "randrange", lambda n: good_idx)

    image, label = ds[junk_idx]

    assert label == ds.samples[good_idx][1] == ds.class_to_idx["a"]
    assert image.size == (8, 8)


def test_truncated_file_loads_with_its_own_label(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {"a/good.jpg": _good, "b/cut.jpg": write_truncated_jpeg})
    cut_idx = next(i for i, (p, _) in enumerate(ds.samples) if p.name == "cut.jpg")

    image, label = ds[cut_idx]

    assert label == ds.class_to_idx["b"]
    assert image.size == (64, 64)


def test_only_unreadable_files_raises(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {"a/junk1.jpg": _junk, "b/junk2.jpg": _junk})
    with pytest.raises(RuntimeError):
        ds[0]


def test_damaged_files_are_reported_once_per_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path, {
        "a/good.jpg": _good, "b/cut.jpg": write_truncated_jpeg, "c/junk.jpg": _junk,
    })
    idx = {p.name: i for i, (p, _) in enumerate(ds.samples)}
    monkeypatch.setattr(data_loader.random, "randrange", lambda n: idx["good.jpg"])
    warnings, errors = [], []
    monkeypatch.setattr(data_loader.logger, "warning", lambda msg, *a: warnings.append(msg))
    monkeypatch.setattr(data_loader.logger, "error", lambda msg, *a: errors.append(msg))

    for _epoch in range(3):
        ds[idx["cut.jpg"]]
        ds[idx["junk.jpg"]]

    assert len(warnings) == 1 and "cut.jpg" in warnings[0]
    assert len(errors) == 1 and "junk.jpg" in errors[0]


def test_report_flags_are_in_shared_memory_for_loader_workers(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {"a/good.jpg": _good})
    assert ds._reported.is_shared()
