"""Unit tests for :mod:`mb.utils.snapshot` (unified snapshot + hashing helpers)."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from pathlib import Path

import pytest

from mb.utils import snapshot as snapshot_mod
from mb.models.types import ModelBuildStepCommand
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.snapshot import (
    UnifiedSnapshot,
    calculate_file_hash,
    find_latest_unified_snapshot_path,
    find_loadable_unified_snapshot_path_for_run_id,
    find_unified_snapshot,
    run_id_from_latest_unified_snapshot,
    flatten_convert_stats_errors,
    generate_run_id,
    preload_gather_cache,
    register_step_error,
    get_potentially_duplicated_items,
    save_unified_snapshot,
    set_step_errors_for_invocation,
)


@pytest.fixture(autouse=True)
def reset_gather_cache() -> None:
    """Isolate tests that touch the global gather-cache."""
    snapshot_mod._gather_cache = None
    snapshot_mod._gather_cache_path = None
    yield
    snapshot_mod._gather_cache = None
    snapshot_mod._gather_cache_path = None


def test_generate_run_id_shape() -> None:
    rid = generate_run_id()
    assert re.match(r"^\d{8}_\d{6}_[0-9a-f]{8}$", rid), rid


def test_calculate_file_hash_md5_and_sha256(tmp_path: Path) -> None:
    p = tmp_path / "blob.bin"
    p.write_bytes(b"hello-world")
    assert calculate_file_hash(p, algorithm="md5") == hashlib.md5(b"hello-world").hexdigest()
    assert calculate_file_hash(p, algorithm="sha256") == hashlib.sha256(b"hello-world").hexdigest()


def test_calculate_file_hash_missing_returns_none(tmp_path: Path) -> None:
    assert calculate_file_hash(tmp_path / "nope.bin", algorithm="md5") is None


def test_preload_gather_cache_with_file_uses_cache_for_md5(tmp_path: Path) -> None:
    raw = tmp_path / "raw_data"
    raw.mkdir()
    fake = raw / "a.jpg"
    fake.write_bytes(b"x")
    known_md5 = hashlib.md5(b"x").hexdigest()
    cache_path = raw / ".gather_cache.pkl"
    cache_path.write_bytes(pickle.dumps({str(fake.resolve()): known_md5}))

    assert preload_gather_cache(raw) is True
    assert calculate_file_hash(fake, algorithm="md5", raw_data_dir=raw) == known_md5


def test_run_id_from_latest_unified_snapshot(tmp_path: Path) -> None:
    raw = tmp_path / "raw_data"
    raw.mkdir()
    snap = UnifiedSnapshot(run_id="rid_newer", raw_data_dir=str(raw))
    older = raw / "snapshot_rid_older.json"
    newer = raw / "snapshot_rid_newer.json"
    assert snap.save(older)
    assert snap.save(newer)
    import os

    os.utime(older, (100, 100))
    os.utime(newer, (200, 200))
    assert run_id_from_latest_unified_snapshot([raw], quiet=True) == "rid_newer"


def test_find_loadable_unified_snapshot_path_for_run_id(tmp_path: Path) -> None:
    raw = tmp_path / "raw_data"
    raw.mkdir()
    snap = UnifiedSnapshot(run_id="rid_a", raw_data_dir=str(raw))
    assert snap.save(raw / "snapshot_rid_a.json")
    assert find_loadable_unified_snapshot_path_for_run_id([raw], "rid_a") == raw / "snapshot_rid_a.json"
    assert find_loadable_unified_snapshot_path_for_run_id([raw], "missing") is None


def test_unified_snapshot_save_load_roundtrip(tmp_path: Path) -> None:
    raw = tmp_path / "raw_data"
    raw.mkdir()
    snap = UnifiedSnapshot(run_id="unit_run", raw_data_dir=str(raw), data_dir=str(tmp_path / "data"))
    snap.images["deadbeef"] = {
        "original": {
            "basename": "a.jpg",
            "hash": "deadbeef",
            "path": "class_a/a.jpg",
            "format": ".jpg",
        },
        "converted": None,
        "dataset": None,
        "training": None,
    }
    snap.training_timing = {
        "version": 1,
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "framework": "pytorch",
        "architecture": "resnet18",
        "model_type": "image_classification",
        "seconds": {"train": 1.0, "evaluate": 0.5, "total": 1.5},
    }
    out = tmp_path / "snap.json"
    assert snap.save(out)
    loaded = UnifiedSnapshot.load(out)
    assert loaded is not None
    assert loaded.run_id == "unit_run"
    assert loaded.raw_data_directory == str(raw)
    assert "deadbeef" in loaded.images
    assert loaded.images["deadbeef"]["original"]["basename"] == "a.jpg"
    assert loaded.training_timing is not None
    assert loaded.training_timing["seconds"]["total"] == 1.5
    assert loaded.to_dict().get("training_timing", {}).get("framework") == "pytorch"


def test_step_errors_roundtrip(tmp_path: Path) -> None:
    raw = tmp_path / "raw_data"
    raw.mkdir()
    snap = UnifiedSnapshot(run_id="e_run", raw_data_dir=str(raw))
    t0 = "2026-04-08T12:00:00+00:00"
    register_step_error(snap, ModelBuildStepCommand.CONVERT.value, t0, "copy: ('/a', 'broken')")
    set_step_errors_for_invocation(
        snap, ModelBuildStepCommand.CREATE_DATASET.value, "2026-04-08T13:00:00+00:00", []
    )
    out = tmp_path / "snap.json"
    assert snap.save(out)
    loaded = UnifiedSnapshot.load(out)
    assert loaded is not None
    assert loaded.step_errors[ModelBuildStepCommand.CONVERT.value][t0][0].startswith("copy:")
    assert (
        loaded.step_errors[ModelBuildStepCommand.CREATE_DATASET.value]["2026-04-08T13:00:00+00:00"]
        == []
    )


def test_flatten_convert_stats_errors() -> None:
    from collections import defaultdict

    d = defaultdict(list)
    d["copy"].append(("/x", "oops"))
    d["conversion"].append("/y")
    lines = flatten_convert_stats_errors(d)
    assert any("copy:" in ln for ln in lines)
    assert any("conversion:" in ln for ln in lines)


def test_find_latest_unified_snapshot_path_prefers_newest_mtime(tmp_path: Path) -> None:
    d = tmp_path / "raw"
    d.mkdir()
    older = d / "snapshot_old.json"
    newer = d / "snapshot_new.json"
    older.write_text('{"run_id":"old"}', encoding="utf-8")
    newer.write_text('{"run_id":"new"}', encoding="utf-8")
    import os

    os.utime(older, (100, 100))
    os.utime(newer, (200, 200))
    got = find_latest_unified_snapshot_path([d])
    assert got is not None and got.name == "snapshot_new.json"


def test_find_unified_snapshot_by_run_id(tmp_path: Path) -> None:
    d = tmp_path / "search"
    d.mkdir()
    s1 = UnifiedSnapshot(run_id="r1", raw_data_dir="raw")
    assert s1.save(d / "snapshot_r1.json")
    s2 = UnifiedSnapshot(run_id="r2", raw_data_dir="raw")
    assert s2.save(d / "snapshot_r2.json")

    got = find_unified_snapshot([d], run_id="r1")
    assert got is not None and got.run_id == "r1"


def test_find_unified_snapshot_latest_picks_lexicographically_last(tmp_path: Path) -> None:
    d = tmp_path / "search"
    d.mkdir()
    for rid in ("aaa", "zzz"):
        UnifiedSnapshot(run_id=rid, raw_data_dir="raw").save(d / f"snapshot_{rid}.json")

    got = find_unified_snapshot([d], run_id=None)
    assert got is not None and got.run_id == "zzz"


def test_save_unified_snapshot_returns_path(tmp_path: Path) -> None:
    snap = UnifiedSnapshot(run_id="rid", raw_data_dir="raw")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    path = save_unified_snapshot(snap, out_dir, logger=None)
    assert path is not None and path.name == "snapshot_rid.json" and path.exists()


def test_add_training_image_normalizes_path_separators() -> None:
    """Dataset paths are stored with ``/``; training scan may pass Windows ``\\`` paths."""
    snap = UnifiedSnapshot(run_id="x", raw_data_dir="raw")
    snap.images["k"] = {
        "original": {"hash": "k", "basename": "a.jpg", "path": "p", "format": ".jpg"},
        "converted": None,
        "dataset": {"path": "train/c/a.jpg", "split": "train", "class": "c"},
        "training": None,
    }
    snap.add_training_image("train", "c", r"train\c\a.jpg", "deadbeef", "a.jpg")
    tr = snap.images["k"].get("training")
    assert tr is not None
    assert tr["path"] == "train/c/a.jpg"


def test_unified_snapshot_to_dict_summary_counts() -> None:
    snap = UnifiedSnapshot(run_id="x", raw_data_dir="raw")
    snap.images["a"] = {
        "original": {"hash": "a", "basename": "1.jpg", "path": "p", "format": ".jpg"},
        "converted": {"md5": "m"},
        "dataset": {"path": "train/c/1.jpg", "split": "train"},
        "training": {"split": "train"},
    }
    d = snap.to_dict()
    assert d["summary"]["total_images"] == 1
    assert d["summary"]["converted_count"] == 1
    assert d["summary"]["dataset_count"] == 1
    assert d["summary"]["training_count"] == 1


def test_set_deduplication_results_and_get_potentially_duplicated_items(tmp_path: Path) -> None:
    raw = tmp_path / "raw_data"
    raw.mkdir()
    snap = UnifiedSnapshot(run_id="rid", raw_data_dir=str(raw))
    snap.images["h1"] = {
        "original": {"hash": "h1", "basename": "a.jpg", "path": "x", "format": ".jpg"},
        "converted": {"path": "coherent/CONVERTED/a.jpg", "basename": "a.jpg", "class": "coherent"},
        "dataset": None,
        "training": None,
    }
    snap.images["h2"] = {
        "original": {"hash": "h2", "basename": "b.jpg", "path": "x", "format": ".jpg"},
        "converted": {"path": "coherent/CONVERTED/b.jpg", "basename": "b.jpg", "class": "coherent"},
        "dataset": None,
        "training": None,
    }

    snap.set_deduplication_results(
        [
            {
                "hash": "md5dup",
                "files": [
                    str(raw / "coherent" / "CONVERTED" / "a.jpg"),
                    str(raw / "coherent" / "CONVERTED" / "b.jpg"),
                ],
            }
        ]
    )
    dup_items = get_potentially_duplicated_items(snap)
    assert len(dup_items) == 2
    assert all(item["duplicate_group_ids"] for item in dup_items)


def _converted_record(original_hash: str, class_name: str, basename: str) -> dict:
    """Snapshot record for a still that convert re-encoded (converted MD5 != original hash)."""
    return {
        "original": {
            "hash": original_hash,
            "basename": basename.replace(".jpg", ".png"),
            "path": f"{class_name}/src/{basename.replace('.jpg', '.png')}",
            "format": ".png",
        },
        "converted": {
            "class": class_name,
            "path": f"{class_name}/CONVERTED/{basename}",
            "basename": basename,
            "md5": f"md5_{original_hash}",
            "sha256": f"sha_{original_hash}",
            "was_converted": True,
        },
        "dataset": None,
        "training": None,
    }


def test_add_dataset_image_matches_reencoded_files_by_converted_path_then_basename() -> None:
    snap = UnifiedSnapshot(run_id="x", raw_data_dir="raw")
    # Same converted basename in two classes: the exact path must pick the right record.
    snap.images["h1"] = _converted_record("h1", "a", "img_1.jpg")
    snap.images["h2"] = _converted_record("h2", "b", "img_1.jpg")
    snap.images["h3"] = _converted_record("h3", "a", "moved_2.jpg")

    snap.add_dataset_image("b", r"b\CONVERTED\img_1.jpg", "img_1.jpg", "new_md5_1", "s1",
                           "train/b/s1.jpg", "s1.jpg")
    assert snap.images["h2"]["dataset"]["path"] == "train/b/s1.jpg"
    assert snap.images["h1"]["dataset"] is None

    # Moved to another class after convert: path no longer matches, basename does.
    snap.add_dataset_image("b", "b/CONVERTED/moved_2.jpg", "moved_2.jpg", "new_md5_2", "s2",
                           "train/b/s2.jpg", "s2.jpg")
    assert snap.images["h3"]["dataset"]["class"] == "b"
    assert snap.images["h3"]["converted"]["class"] == "a"

    # No converted match: falls back to the original stem (orphan.png -> orphan).
    snap.images["h4"] = {
        "original": {"hash": "h4", "basename": "orphan.png", "path": "c/orphan.png", "format": ".png"},
        "converted": None,
        "dataset": None,
        "training": None,
    }
    snap.add_dataset_image("c", "c/CONVERTED/orphan.jpg", "orphan.jpg", "new_md5_3", "s3",
                           "train/c/s3.jpg", "s3.jpg")
    assert snap.images["h4"]["dataset"]["path"] == "train/c/s3.jpg"

    # Nothing matches: a new record keyed by the converted MD5.
    snap.add_dataset_image("c", "c/CONVERTED/unknown.jpg", "unknown.jpg", "new_md5_4", "s4",
                           "train/c/s4.jpg", "s4.jpg")
    assert snap.images["new_md5_4"]["dataset"]["path"] == "train/c/s4.jpg"
    assert len(snap.images) == 5


def test_add_dataset_image_sees_records_changed_after_lookup_indexes_were_built() -> None:
    snap = UnifiedSnapshot(run_id="x", raw_data_dir="raw")
    snap.images["h1"] = _converted_record("h1", "a", "one.jpg")
    snap.add_dataset_image("a", "a/CONVERTED/one.jpg", "one.jpg", "m1", "s1", "train/a/s1.jpg", "s1.jpg")
    assert snap.images["h1"]["dataset"] is not None

    # Updated through convert: the indexes are invalidated.
    snap.add_post_conversion_image("a", "a/CONVERTED/one_v2.jpg", "one_v2.jpg", "m1b", "s1b",
                                   original_info={"original_hash": "h1"})
    snap.add_dataset_image("a", "a/CONVERTED/one_v2.jpg", "one_v2.jpg", "m1c", "s1c",
                           "train/a/s1c.jpg", "s1c.jpg")
    assert snap.images["h1"]["dataset"]["path"] == "train/a/s1c.jpg"

    # Added directly to ``images``: the record count changed, so the indexes are rebuilt.
    snap.images["h2"] = _converted_record("h2", "a", "two.jpg")
    snap.add_dataset_image("a", "a/CONVERTED/two.jpg", "two.jpg", "m2", "s2", "train/a/s2.jpg", "s2.jpg")
    assert snap.images["h2"]["dataset"]["path"] == "train/a/s2.jpg"

    # Edited in place (same record count): a hit that no longer matches forces a rebuild.
    snap.images["h1"]["converted"]["path"] = "a/CONVERTED/renamed.jpg"
    snap.images["h1"]["converted"]["basename"] = "renamed.jpg"
    snap.images["h2"]["converted"]["path"] = "a/CONVERTED/one_v2.jpg"
    snap.images["h2"]["converted"]["basename"] = "one_v2.jpg"
    snap.add_dataset_image("a", "a/CONVERTED/one_v2.jpg", "one_v2.jpg", "m3", "s3", "train/a/s3.jpg", "s3.jpg")
    assert snap.images["h2"]["dataset"]["path"] == "train/a/s3.jpg"
    assert snap.images["h1"]["dataset"]["path"] == "train/a/s1c.jpg"


def test_update_dataset_split_and_remove_dataset_image_keep_path_index() -> None:
    snap = UnifiedSnapshot(run_id="x", raw_data_dir="raw")
    snap.images["h1"] = _converted_record("h1", "a", "one.jpg")
    snap.images["h2"] = _converted_record("h2", "a", "two.jpg")
    snap.add_dataset_image("a", "a/CONVERTED/one.jpg", "one.jpg", "m1", "s1", "train/a/s1.jpg", "s1.jpg")
    snap.add_dataset_image("a", "a/CONVERTED/two.jpg", "two.jpg", "m2", "s2", "train/a/s2.jpg", "s2.jpg")

    assert snap.update_dataset_split("train/a/s1.jpg", "test")
    assert snap.images["h1"]["dataset"]["path"] == "test/a/s1.jpg"
    assert snap.images["h1"]["dataset"]["split"] == "test"
    assert snap._get_image_record_by_dataset_path("test/a/s1.jpg") is snap.images["h1"]
    assert snap._dataset_path_index.get("train/a/s1.jpg") is None

    assert snap.remove_dataset_image(r"train\a\s2.jpg")
    assert snap.images["h2"]["dataset"] is None
    assert snap._get_image_record_by_dataset_path("train/a/s2.jpg") is None
    assert not snap.remove_dataset_image("train/a/s2.jpg")


def test_reset_dataset_and_training_keeps_earlier_stages() -> None:
    snap = UnifiedSnapshot(run_id="x", raw_data_dir="raw")
    snap.images["h1"] = _converted_record("h1", "a", "one.jpg")
    snap.images["h2"] = _converted_record("h2", "a", "two.jpg")
    snap.add_dataset_image("a", "a/CONVERTED/one.jpg", "one.jpg", "m1", "s1", "train/a/s1.jpg", "s1.jpg")
    snap.add_training_image("train", "a", "train/a/s1.jpg", "m1", "s1.jpg")
    snap.training_timing = {"version": 1}
    for step in (ModelBuildStepCommand.CREATE_DATASET.value, ModelBuilderTaskType.TRAIN.value,
                 ModelBuildStepCommand.CONVERT.value):
        set_step_errors_for_invocation(snap, step, "2026-01-01T00:00:00", ["problem"])
    converted = dict(snap.images["h1"]["converted"])

    assert snap.reset_dataset_and_training() == 1

    assert snap.images["h1"]["dataset"] is None
    assert snap.images["h1"]["training"] is None
    assert snap.images["h1"]["converted"] == converted
    assert snap._get_image_record_by_dataset_path("train/a/s1.jpg") is None
    assert snap.training_timing is None
    assert set(snap.step_errors) == {ModelBuildStepCommand.CONVERT.value}

    snap.add_dataset_image("a", "a/CONVERTED/two.jpg", "two.jpg", "m2", "s2", "train/a/s2.jpg", "s2.jpg")
    assert snap._get_image_record_by_dataset_path("train/a/s2.jpg") is snap.images["h2"]


def test_save_failure_keeps_existing_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "snapshot_keep.json"
    snap = UnifiedSnapshot(run_id="keep", raw_data_dir=str(tmp_path))
    assert snap.save(out)
    before = out.read_bytes()

    def fail() -> dict:
        raise OSError("disk full")

    monkeypatch.setattr(snap, "to_dict", fail)
    assert not snap.save(out)
    assert out.read_bytes() == before
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("run_id", ["x/../../evil", "..", "a\\b", "", 5])
def test_snapshot_with_a_path_as_run_id_is_ignored(tmp_path: Path, run_id: object) -> None:
    """The run ID names the file the snapshot is saved to."""
    path = tmp_path / "snapshot_a.json"
    path.write_text(json.dumps({"run_id": run_id, "raw_data_directory": "raw"}), encoding="utf-8")
    assert UnifiedSnapshot.load(path) is None
