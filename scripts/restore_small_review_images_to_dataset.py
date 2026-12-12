#!/usr/bin/env python3
"""
Restore images kept from ``raw_data/<class>/small_images_review/`` into an existing dataset,
without rerunning ``mb data create-dataset``.

``mb data deduplicate`` moves converted images whose shorter side is 80-250 px out of
``CONVERTED/`` into that folder for review; whatever is still there is treated as kept. This
is for when create-dataset ran before those were moved back. Create-dataset's own
``<data_dir>/invalid_size_review/`` is not handled: its images already failed the checks below.

For each image, this script does what create-dataset would have done for it:

    - skips it if it fails create-dataset's checks (unreadable, file size outside
      [MIN_FILE_SIZE, MAX_FILE_SIZE], or below the tiny-geometry floor for --image-size);
    - skips it if an identical file (same SHA-256) is already in train/ or test/;
    - moves it back to ``raw_data/<class>/CONVERTED/`` at the same relative path, so a later
      create-dataset includes it;
    - copies it to ``<data_dir>/train/<class>/<sha256>.jpg`` and records it in the unified
      snapshot's dataset stage.

The updated snapshot is written to ``<data_dir>/small_review_update_<run_id>_<time>.json``;
the original ``snapshot_<run_id>.json`` is left as it is, to be replaced after checking.

Added images go to train/ only; the test split is left as it is. Skipped images stay in
small_images_review. Dry run by default; pass --apply to make changes.

Uses ``DatasetCreator._tiny_geometry_review_reason`` (private), so it must follow any
rename of that method.

Usage (--config takes data.raw_data_dir, data.data_dir and data.image_size from the
pipeline config, overriding --raw-data-dir, --data-dir and --image-size):
    python scripts/restore_small_review_images_to_dataset.py --config nsfw_classifier_resnet34.yaml
    python scripts/restore_small_review_images_to_dataset.py --config nsfw_classifier_resnet34.yaml --apply
    python scripts/restore_small_review_images_to_dataset.py --raw-data-dir data --data-dir dataset
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

from PIL import Image, UnidentifiedImageError

from mb.data.class_layout import CONVERTED_MEDIA_SUBDIR
from mb.data.dataset import MAX_FILE_SIZE, MIN_FILE_SIZE, DatasetCreator
from mb.pipeline_config import reload_pipeline_config
from mb.utils.snapshot import find_unified_snapshot
from mb.utils.translations import _

SMALL_REVIEW_SUBDIR = "small_images_review"
JPEG_SUFFIXES = (".jpg", ".jpeg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=_("Restore images kept in small_images_review into an existing dataset.")
    )
    parser.add_argument("--config", type=Path, default=None,
                        help=_("Pipeline config YAML; its data paths and image size override the "
                               "--raw-data-dir, --data-dir and --image-size options."))
    parser.add_argument("--raw-data-dir", type=Path, default=None,
                        help=_("Raw data folder holding <class>/CONVERTED and <class>/small_images_review."))
    parser.add_argument("--data-dir", type=Path, default=None,
                        help=_("Dataset folder holding train/ and test/ and the dataset snapshot."))
    parser.add_argument("--image-size", type=int, default=320,
                        help=_("The pipeline's data.image_size; sets the tiny-geometry floor (default 320)."))
    parser.add_argument("--run-id", default=None,
                        help=_("Snapshot run ID in --data-dir (default: the latest snapshot there)."))
    parser.add_argument("--apply", action="store_true",
                        help=_("Make the changes; without it, only report what would happen."))
    return parser.parse_args()


def resolve_settings(args: argparse.Namespace) -> Tuple[Path, Path, int]:
    """``(raw_data_dir, data_dir, image_size)`` from --config when given, else the options."""
    if args.config is None:
        if args.raw_data_dir is None or args.data_dir is None:
            raise SystemExit(_("ERROR: pass --config, or both --raw-data-dir and --data-dir"))
        return args.raw_data_dir.resolve(), args.data_dir.resolve(), args.image_size
    if not args.config.is_file():
        raise SystemExit(_("ERROR: config not found: {path}").format(path=args.config))
    pc = reload_pipeline_config(args.config, force=True)
    if pc.get("data.class_qualifying_subdir"):
        raise SystemExit(_("ERROR: data.class_qualifying_subdir is set; this script only "
                           "handles the raw_data/<class>/CONVERTED layout"))
    raw_data_dir = pc.path("data.raw_data_dir", "raw_data")
    data_dir = pc.path("data.data_dir", "data")
    try:
        image_size = int(pc.get("data.image_size"))
    except (TypeError, ValueError):
        image_size = args.image_size
    for name, given, used in (("--raw-data-dir", args.raw_data_dir, raw_data_dir),
                              ("--data-dir", args.data_dir, data_dir)):
        if given is not None and given.resolve() != used.resolve():
            print(_("Note: {name} {given} ignored; the config gives {used}").format(
                name=name, given=given, used=used))
    return raw_data_dir.resolve(), data_dir.resolve(), image_size


def file_hashes(path: Path) -> Tuple[str, str]:
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def existing_dataset_files(data_dir: Path) -> Dict[str, str]:
    """SHA-256 stem -> ``split/class`` for every ``*.jpg`` already in train/ and test/."""
    found: Dict[str, str] = {}
    for split in ("train", "test"):
        split_dir = data_dir / split
        if not split_dir.is_dir():
            continue
        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                for f in class_dir.glob("*.jpg"):
                    found.setdefault(f.stem, f"{split}/{class_dir.name}")
    return found


def skip_reason(creator: DatasetCreator, path: Path, image_size: int) -> str | None:
    """create-dataset's corrupt-image and invalid-size checks, for one file."""
    if not creator.validate_image(path):
        return _("unreadable")
    size = path.stat().st_size
    if size < MIN_FILE_SIZE or size > MAX_FILE_SIZE:
        return _("file size out of range")
    try:
        with Image.open(path) as img:
            w, h = img.size
    except (UnidentifiedImageError, OSError, ValueError):
        return _("unreadable")
    if creator._tiny_geometry_review_reason(image_size, w, h) is not None:
        return _("too small")
    return None


def main() -> int:
    args = parse_args()
    raw_data_dir, data_dir, image_size = resolve_settings(args)
    train_dir = data_dir / "train"
    if not train_dir.is_dir():
        print(_("ERROR: no train/ folder in {data_dir}").format(data_dir=data_dir))
        return 1

    snapshot = find_unified_snapshot([data_dir], run_id=args.run_id)
    if snapshot is None:
        print(_("ERROR: no unified snapshot found in {data_dir}").format(data_dir=data_dir))
        return 1
    if not snapshot.data_directory:
        snapshot.data_directory = str(data_dir)

    creator = DatasetCreator(raw_data_dir=raw_data_dir, data_dir=data_dir)
    existing = existing_dataset_files(data_dir)
    class_names = sorted(d.name for d in train_dir.iterdir() if d.is_dir())

    added: Counter = Counter()
    skipped: Dict[str, Counter] = defaultdict(Counter)
    mode = "APPLY" if args.apply else "DRY RUN"
    print(_("[{mode}] raw data {raw}; dataset {data}; image size {size}").format(
        mode=mode, raw=raw_data_dir, data=data_dir, size=image_size))
    print(_("Snapshot run_id {run_id}; classes: {classes}").format(
        run_id=snapshot.run_id, classes=", ".join(class_names)))

    for class_name in class_names:
        review_dir = raw_data_dir / class_name / SMALL_REVIEW_SUBDIR
        if not review_dir.is_dir():
            continue
        converted_dir = raw_data_dir / class_name / CONVERTED_MEDIA_SUBDIR
        files = sorted(p for p in review_dir.rglob("*") if p.is_file())
        for path in files:
            if path.suffix.lower() not in JPEG_SUFFIXES:
                skipped[class_name][_("not a JPEG")] += 1
                continue
            reason = skip_reason(creator, path, image_size)
            if reason:
                skipped[class_name][reason] += 1
                continue
            md5, sha = file_hashes(path)
            if sha in existing:
                skipped[class_name][_("already in {where}").format(where=existing[sha])] += 1
                continue
            converted_path = converted_dir / path.relative_to(review_dir)
            if converted_path.exists():
                skipped[class_name][_("name taken in CONVERTED")] += 1
                continue

            if args.apply:
                converted_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(converted_path))
                target = train_dir / class_name / f"{sha}.jpg"
                shutil.copy2(converted_path, target)
                snapshot.add_dataset_image(
                    class_name=class_name,
                    converted_path=converted_path.relative_to(raw_data_dir).as_posix(),
                    converted_basename=converted_path.name,
                    converted_md5=md5,
                    converted_sha256=sha,
                    final_path=f"train/{class_name}/{target.name}",
                    final_basename=target.name,
                )
            existing[sha] = f"train/{class_name}"
            added[class_name] += 1

    for class_name in class_names:
        if added[class_name] or skipped[class_name]:
            details = ", ".join(f"{k}: {v}" for k, v in sorted(skipped[class_name].items()))
            print(_("  {class_name}: added {n}; skipped {skipped}").format(
                class_name=class_name, n=added[class_name], skipped=details or _("none")))
    total = sum(added.values())
    print(_("Total added to train: {total}").format(total=total))

    if args.apply and total:
        # Written beside the original, which stays untouched. The name doesn't match
        # ``snapshot_*.json``, so mb never loads it until it is renamed over the original.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = data_dir / f"small_review_update_{snapshot.run_id}_{stamp}.json"
        if not snapshot.save(out):
            print(_("ERROR: images were added but the updated snapshot could not be saved"))
            return 1
        print(_("Updated snapshot written to: {out}").format(out=out))
        print(_("The original snapshot is unchanged. After checking the copy, replace "
                "{original} with it.").format(original=data_dir / f"snapshot_{snapshot.run_id}.json"))
    elif not args.apply:
        print(_("Nothing was changed. Rerun with --apply to add these images."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
