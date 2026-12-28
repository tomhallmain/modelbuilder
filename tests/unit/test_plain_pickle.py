"""Hash caches are read without running code stored in them."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from mb.data.deduplicate import ImageDeduplicator
from mb.data.gather import ImageGatherer
from mb.models.types import ModelType
from mb.utils import snapshot as snapshot_mod
from mb.utils.plain_pickle import load_plain_pickle


class _TouchOnLoad:
    """Unpickling an instance creates *marker*, standing in for arbitrary code."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


@pytest.fixture
def marker(tmp_path: Path) -> Path:
    return tmp_path / "code_ran"


@pytest.fixture
def raw_dir(tmp_path: Path, marker: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A raw data dir whose hash cache carries code."""
    raw = tmp_path / "raw_data"
    raw.mkdir()
    (raw / ".gather_cache.pkl").write_bytes(pickle.dumps({"a.jpg": _TouchOnLoad(marker)}))
    assert not marker.exists()
    # The snapshot loader also looks for raw_data/ relative to the working directory.
    elsewhere = tmp_path / "cwd" / "sub"
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(snapshot_mod, "_gather_cache", None)
    monkeypatch.setattr(snapshot_mod, "_gather_cache_path", None)
    return raw


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize(
    "data",
    [{}, {"a.jpg": "0f3a"}, {"a.jpg": {"hash": "0f3a", "mtime": 1.5, "size": 3}}],
)
def test_cache_formats_load(tmp_path: Path, data: dict, protocol: int) -> None:
    path = tmp_path / "cache.pkl"
    path.write_bytes(pickle.dumps(data, protocol=protocol))
    with open(path, "rb") as f:
        assert load_plain_pickle(f) == data


def test_deduplicate_refuses_code_in_cache(raw_dir: Path, marker: Path) -> None:
    dedup = ImageDeduplicator(raw_dir)
    dedup.load_cache()
    assert dedup.file_cache == {}
    assert not marker.exists()


def test_gather_refuses_code_in_cache(raw_dir: Path, tmp_path: Path, marker: Path) -> None:
    gatherer = ImageGatherer(
        source_dir=str(tmp_path),
        valid_subdirs=["a"],
        target_dir=raw_dir / "staging",
        target_count=1,
        model_type=ModelType.IMAGE_CLASSIFICATION,
    )
    gatherer.load_cache()
    assert gatherer.file_cache == {}
    assert not marker.exists()


def test_snapshot_refuses_code_in_cache(raw_dir: Path, marker: Path) -> None:
    assert snapshot_mod.preload_gather_cache(raw_dir) is False
    assert not marker.exists()
