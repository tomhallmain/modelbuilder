#!/usr/bin/env python3
"""
Build train/test splits under ``data_dir`` from raw class folders (ImageFolder-style layout).

:class:`DatasetCreator` resolves class names from pipeline YAML and/or discovery
(see :mod:`mb.data.class_layout`), copies validated files with hash-based names,
optionally balances classes, and forms a per-class test split (fixed count per class
or optional ``dataset_weighted`` / modulated counts). PIL validates images
and enforces relaxed on-disk byte bounds; geometry review only removes *tiny* images
(see :meth:`DatasetCreator._tiny_geometry_review_reason`, :func:`min_area_pixels_for_pipeline`).

**CLI:** ``mb data create-dataset``; ``python -m mb.data.dataset`` delegates via
:func:`mb.cli.run_data_subcommand_cli`. Pipeline: gather → convert → this step;
requires a unified snapshot from conversion where applicable.

Implementation notes:
- Efficient image validation using PIL
- Randomization for split creation
- Combined logic for maintainability
"""

import sys
import math
import shutil
import random
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict

# Image processing imports
try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    raise ImportError("Error: PIL/Pillow not available. Image validation is required.")

# Import centralized logging configuration
from mb.utils.command_output import ErrorCode, fail
from mb.utils.logging_setup import log_completion_info, log_startup_info, setup_logging
from mb.utils.translations import _
from mb.cancellation import check_cancel_event
from mb.utils.snapshot import (
    UnifiedSnapshot,
    calculate_file_hash,
    find_unified_snapshot,
    preload_gather_cache,
    save_unified_snapshot,
    set_step_errors_for_invocation,
)
from mb.data.class_layout import (
    discover_raw_data_bucket_names,
    normalize_qualifying_subdir,
    resolve_class_media_dir,
)
from mb.data.media_utils import open_rgb_tolerating_truncation
from mb.models.types import ModelBuildStepCommand
from mb.pipeline_config import get_pipeline_config
from mb.space_estimate import check_create_dataset_allowed
from mb.utils.constants import DatasetSplitMode

# Configure logging
logger = setup_logging(script_name="create_datasets")

DEFAULT_TEST_PER_CLASS = 1000  # Default test-split size per class (CLI / library; pipeline YAML may override)
# On-disk JPEG bounds (relaxed; conversion already produced valid outputs in most workflows).
MIN_FILE_SIZE = 1024  # 1 KiB minimum
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MiB maximum


def _modulated_min_test_low_end_third(n_c: int) -> int:
    """
    Minimum test count so a class devotes at least about a third of its images to test,
    while leaving at least one training image when ``n_c > 1``.
    """
    if n_c < 1:
        return 0
    if n_c == 1:
        return 1
    # ceil(n_c / 3), capped so train keeps ≥ 1 image
    return min((n_c + 2) // 3, n_c - 1)


def modulated_test_count(
    n_c: int,
    n_total: int,
    *,
    anchor: int,
    small_class_threshold: int,
    mean_class_size: Optional[float] = None,
) -> int:
    """
    Per-class test size for ``dataset_weighted`` mode (see module docstring).

    * If ``n_c < small_class_threshold``: ``floor(anchor * (n_c / n_total))`` — small
      classes get a share of the corpus proportional to ``anchor``. The result is then
      raised to at least about a third of ``n_c`` (so tiny proportional allocations are
      not starved of test data), subject to leaving at least one image for training.
    * Else: ``floor(anchor + anchor * (n_c / n_total))`` — larger classes get an
      additive term plus a share, matching the user's ``A + A * (n_c / total)`` sketch.
      When ``mean_class_size`` is set (typically ``n_total /`` number of non-empty classes)
      and ``n_c`` is below that mean, the raw value is capped by
      ``anchor * (n_c / mean_class_size)`` so below-average classes are not assigned a
      full anchor-sized test holdout.

    The result is capped so that when ``n_c > 1`` at least one image remains for training.
    """
    if n_c < 1 or n_total < 1:
        return 0
    r = n_c / n_total
    a = max(1, int(anchor))
    thr = max(1, int(small_class_threshold))
    small_branch = n_c < thr
    if small_branch:
        raw = a * r
    else:
        raw = a + a * r
        if (
            mean_class_size is not None
            and mean_class_size > 0
            and n_c < mean_class_size
        ):
            raw = min(raw, a * (n_c / mean_class_size))
    n_test = int(math.floor(raw))
    n_test = max(1, n_test) if n_c >= 1 else 0
    if small_branch:
        n_test = max(n_test, _modulated_min_test_low_end_third(n_c))
    n_test = min(n_test, n_c)
    if n_c > 1 and n_test >= n_c:
        n_test = n_c - 1
    return n_test

# Geometry helpers vs pipeline ``data.image_size`` (training resizes to ``image_size`` square).
# Values are relaxed vs earlier strict gates; create-dataset only moves *tiny* images to review.
MIN_AREA_FRACTION_OF_IMAGE_SIZE_SQUARED = 0.09
# Retained for documentation / callers; create-dataset no longer rejects on aspect ratio alone.
MAX_ASPECT_RATIO = 20.0

# Only images below these usability floors go to ``invalid_size_review`` (plus byte-bounds above).
MIN_USABLE_SHORTER_EDGE_PX = 50
MIN_USABLE_AREA_PIPELINE_DIVISOR = 8  # max(50², min_area_pixels_for_pipeline(is) // this)


def _normalize_pipeline_image_size(image_size: int) -> int:
    try:
        n = int(image_size)
    except (TypeError, ValueError):
        n = 224
    if n < 1:
        n = 224
    return n


def min_edge_pixels_for_pipeline(image_size: int) -> int:
    """
    Reference shorter-edge scale vs pipeline ``data.image_size`` (relaxed heuristic).

    Uses ``max(24, image_size // 5)`` so the value scales with ``image_size`` while staying
    below historical ``image_size // 4`` strictness.
    """
    n = _normalize_pipeline_image_size(image_size)
    return max(24, n // 5)


def min_area_pixels_for_pipeline(image_size: int) -> int:
    """
    Minimum ``width * height`` (pixels²) allowed before review.

    Uses :data:`MIN_AREA_FRACTION_OF_IMAGE_SIZE_SQUARED` times ``image_size``², with a
    small floor so tiny ``image_size`` values stay usable in tests.
    """
    s = _normalize_pipeline_image_size(image_size)
    return max(32 * 32, int(MIN_AREA_FRACTION_OF_IMAGE_SIZE_SQUARED * s * s))


def unified_snapshot_search_paths_for_dataset(raw_data_dir: Path, data_dir: Path) -> List[Path]:
    """
    Same directory ordering as :meth:`DatasetCreator._run_impl` when calling
    :func:`~mb.utils.snapshot.find_unified_snapshot` with a specific ``run_id``.
    """
    pc = get_pipeline_config()
    qual = normalize_qualifying_subdir(pc.get("data.class_qualifying_subdir"))
    ex = pc.get("data.class_names")
    explicit_list = ex if isinstance(ex, list) else None
    try:
        class_names = discover_raw_data_bucket_names(
            raw_data_dir,
            explicit=explicit_list,
            class_qualifying_subdir=qual,
        )
    except Exception:
        class_names = []

    raw_data_dir = Path(raw_data_dir)
    data_dir = Path(data_dir)
    search_paths: List[Path] = [raw_data_dir, raw_data_dir.parent, data_dir]
    for class_name in class_names:
        search_paths.append(raw_data_dir / class_name)
    return search_paths


class DatasetCreator:
    """Handles the creation of training and test datasets."""
    
    def __init__(
        self,
        raw_data_dir: Path,
        data_dir: Path,
        test_per_class: int = DEFAULT_TEST_PER_CLASS,
        balance_train: bool = False,
        max_train_per_class: Optional[int] = None,
        run_id: Optional[str] = None,
        class_names: Optional[List[str]] = None,
        class_qualifying_subdir: Optional[str] = None,
        skip_space_check: bool = False,
        test_split_mode: Optional[str | DatasetSplitMode] = None,
        test_small_class_threshold: Optional[int] = None,
        reset_snapshot_stages: bool = False,
    ):
        self.raw_data_dir = Path(raw_data_dir)
        self.data_dir = Path(data_dir)
        self.test_per_class = test_per_class
        self.balance_train = balance_train  # If True, balance training set to smallest class
        self.max_train_per_class = max_train_per_class  # Optional: limit per class (None = no limit)
        self.run_id = run_id  # Optional run ID for unified snapshot
        # Clear the snapshot's earlier dataset and training data before recording this run's.
        self.reset_snapshot_stages = reset_snapshot_stages
        self._class_names_override = class_names
        self._class_qualifying_subdir_override = class_qualifying_subdir
        self._skip_space_check = skip_space_check
        self._test_split_mode_override = test_split_mode
        self._test_small_class_threshold_override = test_small_class_threshold
        self._class_names: List[str] = []
        self._class_qualifying_subdir: Optional[str] = None

        # Directory paths
        self.train_dir = self.data_dir / "train"
        self.test_dir = self.data_dir / "test"
        
        # Review directory for invalid-sized images
        self.review_dir = self.data_dir / "invalid_size_review"
        self.review_dir.mkdir(parents=True, exist_ok=True)
        
        # Statistics tracking
        self.stats = {
            'raw_files_found': defaultdict(int),
            'files_copied': defaultdict(int),
            'files_removed_corrupted': defaultdict(int),
            'files_moved_size': defaultdict(int),
            'files_moved_dimensions': defaultdict(int),
            'test_files_moved': defaultdict(int),
            'final_train_counts': defaultdict(int),
            'final_test_counts': defaultdict(int)
        }
        
        # Ensure directories exist
        self.train_dir.mkdir(parents=True, exist_ok=True)
        self.test_dir.mkdir(parents=True, exist_ok=True)
        
        # Unified snapshot (will be loaded)
        self.unified_snapshot: Optional[UnifiedSnapshot] = None
        self._create_dataset_step_started_at: Optional[str] = None
        self._dataset_pipeline_issues: List[str] = []

    def _note_dataset_issue(self, message: str) -> None:
        """Collect human-readable issues for :attr:`UnifiedSnapshot.step_errors`."""
        text = str(message).strip()
        if text:
            self._dataset_pipeline_issues.append(text)

    def _resolve_class_names(self) -> bool:
        """Set :attr:`_class_names` and :attr:`_class_qualifying_subdir` from overrides and pipeline."""
        pc = get_pipeline_config()
        qual = self._class_qualifying_subdir_override
        if qual is None:
            qual = pc.get("data.class_qualifying_subdir")
        self._class_qualifying_subdir = normalize_qualifying_subdir(qual)

        explicit = self._class_names_override
        if explicit is None:
            ex = pc.get("data.class_names")
            explicit = ex if isinstance(ex, list) else None

        names = discover_raw_data_bucket_names(
            self.raw_data_dir,
            explicit=explicit,
            class_qualifying_subdir=self._class_qualifying_subdir,
        )
        self._class_names = names
        if not names:
            logger.error(
                _("No class directories found under %s (check data.class_names / data.class_qualifying_subdir)"),
                self.raw_data_dir,
            )
            return False
        logger.info(_("Class folders for dataset creation: %s"), names)
        return True

    def validate_image(self, image_path: Path) -> bool:
        """
        True if the training loader can decode *image_path*.

        ``verify()`` checks structure only and passes files whose image data is damaged, so
        the image is also fully decoded. A truncated file passes: the training loader decodes
        it as far as its data goes.
        """
        try:
            with Image.open(image_path) as img:
                img.verify()
            open_rgb_tolerating_truncation(image_path)
            return True
        except Exception:
            return False
    
    
    def copy_files_to_train(self) -> None:
        """Copy files from raw_data to train directory with hash-based filenames."""
        logger.info("Copying images to training folder...")
        
        # Preload gather cache for faster hash lookups
        cache_loaded = preload_gather_cache(self.raw_data_dir)
        if cache_loaded:
            logger.info("Gather cache loaded successfully - hash lookups will be faster")
        
        for class_name in self._class_names:
            check_cancel_event(getattr(self, "_cancel_event", None))
            raw_class_dir = self.raw_data_dir / class_name
            train_class_dir = self.train_dir / class_name
            
            if not raw_class_dir.exists():
                logger.warning(
                    _(
                        "Raw data directory for class '{class_name}' does not exist: "
                        "{raw_class_dir}"
                    ).format(class_name=class_name, raw_class_dir=raw_class_dir))
                continue
                
            train_class_dir.mkdir(exist_ok=True)

            media_dir = resolve_class_media_dir(raw_class_dir, self._class_qualifying_subdir)
            if media_dir is None or not media_dir.exists():
                logger.warning(
                    _("No image source directory for class '%s' (expected layout under %s); skipping"),
                    class_name,
                    raw_class_dir,
                )
                continue

            image_files = list(media_dir.glob("*.jpg")) + list(media_dir.glob("*.jpeg"))
            self.stats['raw_files_found'][class_name] = len(image_files)
            
            logger.info(f"Found {len(image_files)} images for class '{class_name}'")
            
            for idx, image_file in enumerate(image_files, 1):
                # Log progress every 1000 files
                if idx % 1000 == 0:
                    check_cancel_event(getattr(self, "_cancel_event", None))
                    logger.info(f"Processing {class_name}: {idx}/{len(image_files)} images ({idx*100//len(image_files)}%)")
                
                # No .is_file() check needed - glob() only returns files
                # Calculate both MD5 (for matching) and SHA256 (for filename)
                # Pass raw_data_dir to enable gather cache lookup
                md5_hash = calculate_file_hash(image_file, algorithm='md5', raw_data_dir=self.raw_data_dir, unified_snapshot=self.unified_snapshot, logger=logger)
                sha256_hash = calculate_file_hash(image_file, algorithm='sha256', raw_data_dir=self.raw_data_dir, logger=logger)
                
                # Skip if hash calculation failed
                if md5_hash is None or sha256_hash is None:
                    logger.warning(
                        _(
                            "Failed to calculate hash for {image_file}, skipping"
                        ).format(image_file=image_file))
                    self._note_dataset_issue(f"hash_failed: {image_file}")
                    continue
                
                # Generate hash-based filename (using SHA256)
                target_path = train_class_dir / f"{sha256_hash}.jpg"
                
                # Copy file
                shutil.copy2(image_file, target_path)
                self.stats['files_copied'][class_name] += 1
                
                # Record in unified snapshot - method will find the record itself
                if self.unified_snapshot:
                    self.unified_snapshot.add_dataset_image(
                        class_name=class_name,
                        converted_path=str(image_file.relative_to(self.raw_data_dir)),
                        converted_basename=image_file.name,
                        converted_md5=md5_hash,
                        converted_sha256=sha256_hash,
                        final_path=f"train/{class_name}/{sha256_hash}.jpg",
                        final_basename=f"{sha256_hash}.jpg"
                    )
            
            # Log completion for this class
            logger.info(f"Completed processing {class_name}: {len(image_files)} images processed")
    
    def remove_corrupted_images(self) -> None:
        """Remove corrupted images using efficient PIL validation."""
        logger.info("Removing corrupted images...")
        
        for class_name in self._class_names:
            check_cancel_event(getattr(self, "_cancel_event", None))
            train_class_dir = self.train_dir / class_name
            if not train_class_dir.exists():
                continue
                
            image_files = list(train_class_dir.glob("*.jpg"))
            logger.info(f"Validating {len(image_files)} images for class '{class_name}'")
            removed_count = 0
            
            for idx, image_file in enumerate(image_files, 1):
                # Log progress every 1000 files
                if idx % 1000 == 0:
                    check_cancel_event(getattr(self, "_cancel_event", None))
                    logger.info(f"Validating {class_name}: {idx}/{len(image_files)} images ({idx*100//len(image_files)}%)")
                
                if not self.validate_image(image_file):
                    logger.debug(f"Removing corrupted image: {image_file}")
                    # Remove from snapshot
                    final_path = f"train/{class_name}/{image_file.name}"
                    if self.unified_snapshot:
                        self.unified_snapshot.remove_dataset_image(final_path)
                    image_file.unlink()
                    removed_count += 1
            
            self.stats['files_removed_corrupted'][class_name] = removed_count
            logger.info(f"Completed validation for {class_name}: {len(image_files)} checked, {removed_count} corrupted images removed")
    
    def _pipeline_image_size(self) -> int:
        raw = get_pipeline_config().get("data.image_size")
        try:
            n = int(raw) if raw is not None else 224
        except (TypeError, ValueError):
            n = 224
        return _normalize_pipeline_image_size(n)

    def _tiny_geometry_review_reason(self, image_size: int, w: int, h: int) -> Optional[str]:
        """
        If the image is too small to bother training on, return a reason; else None.

        Uses an absolute ~50×50-style floor and a relaxed fraction of
        :func:`min_area_pixels_for_pipeline` — not the full pipeline min area.
        Aspect ratio alone never triggers review.
        """
        shorter = min(w, h)
        longer = max(w, h)
        if shorter < 1 or longer < 1:
            return f"invalid dimensions ({w}x{h} px)"
        if shorter < MIN_USABLE_SHORTER_EDGE_PX:
            return (
                f"shorter edge too small ({w}x{h} px; min {MIN_USABLE_SHORTER_EDGE_PX} px)"
            )
        area = w * h
        min_area_px = min_area_pixels_for_pipeline(image_size)
        area_floor = max(
            MIN_USABLE_SHORTER_EDGE_PX * MIN_USABLE_SHORTER_EDGE_PX,
            min_area_px // MIN_USABLE_AREA_PIPELINE_DIVISOR,
        )
        if area < area_floor:
            return (
                f"not enough pixels ({w}x{h} = {area} px²; relaxed min {area_floor} px² "
                f"(image_size={image_size})"
            )
        return None

    def _move_train_image_to_review(self, class_name: str, image_file: Path, reason: str) -> None:
        self._note_dataset_issue(f"review {class_name}/{image_file.name}: {reason}")
        logger.warning(
            _("Image %s in class '%s' is %s, moving to review directory"),
            image_file.name,
            class_name,
            reason,
        )
        final_path = f"train/{class_name}/{image_file.name}"
        if self.unified_snapshot:
            self.unified_snapshot.remove_dataset_image(final_path)

        relative_path = image_file.relative_to(self.train_dir)
        target_path = self.review_dir / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        counter = 1
        original_target = target_path
        while target_path.exists():
            stem = original_target.stem
            suffix = original_target.suffix
            target_path = original_target.parent / f"{stem}_{counter}{suffix}"
            counter += 1

        shutil.move(str(image_file), str(target_path))
        logger.debug("Moved invalid image: %s (%s) -> %s", image_file.name, reason, target_path)

    def remove_invalid_sized_images(self) -> None:
        """
        Move images with invalid on-disk byte size or *tiny* geometry to review.

        Geometry: only images shorter than :data:`MIN_USABLE_SHORTER_EDGE_PX` or below a
        relaxed area floor derived from :func:`min_area_pixels_for_pipeline` are removed.
        Conversion is assumed to have produced reasonable JPEGs; this step catches
        pathological tiny inputs only.
        """
        image_size = self._pipeline_image_size()
        min_area_px = min_area_pixels_for_pipeline(image_size)
        area_floor = max(
            MIN_USABLE_SHORTER_EDGE_PX * MIN_USABLE_SHORTER_EDGE_PX,
            min_area_px // MIN_USABLE_AREA_PIPELINE_DIVISOR,
        )
        logger.info(
            "Checking images for file size and tiny dimensions "
            "(image_size=%s: byte range [%s, %s], geometry: min shorter edge >= %s px, "
            "min area >= %s px²; aspect not gated)...",
            image_size,
            MIN_FILE_SIZE,
            MAX_FILE_SIZE,
            MIN_USABLE_SHORTER_EDGE_PX,
            area_floor,
        )

        for class_name in self._class_names:
            train_class_dir = self.train_dir / class_name
            if not train_class_dir.exists():
                continue

            image_files = list(train_class_dir.glob("*.jpg"))
            moved_bytes = 0
            moved_dims = 0

            for image_file in image_files:
                file_size = image_file.stat().st_size

                if file_size < MIN_FILE_SIZE or file_size > MAX_FILE_SIZE:
                    if file_size < MIN_FILE_SIZE:
                        reason = f"too small ({file_size} bytes < {MIN_FILE_SIZE} bytes)"
                    else:
                        reason = f"too large ({file_size} bytes > {MAX_FILE_SIZE} bytes)"
                    self._move_train_image_to_review(class_name, image_file, reason)
                    moved_bytes += 1
                    continue

                try:
                    with Image.open(image_file) as img:
                        w, h = img.size
                except (UnidentifiedImageError, OSError, ValueError) as e:
                    self._move_train_image_to_review(
                        class_name,
                        image_file,
                        f"could not read dimensions ({e})",
                    )
                    moved_dims += 1
                    continue

                dim_reason = self._tiny_geometry_review_reason(image_size, w, h)
                if dim_reason is not None:
                    self._move_train_image_to_review(class_name, image_file, dim_reason)
                    moved_dims += 1

            self.stats['files_moved_size'][class_name] = moved_bytes
            self.stats['files_moved_dimensions'][class_name] = moved_dims
            if moved_bytes > 0 or moved_dims > 0:
                logger.info(
                    "Moved from class '%s': %s invalid file size, %s invalid dimensions → review",
                    class_name,
                    moved_bytes,
                    moved_dims,
                )
            else:
                logger.info(f"No invalid-sized images found in class '{class_name}'")
    
    def balance_training_set(self) -> None:
        """
        Balance training set by randomly sampling from each class.
        If balance_train=True: balances to smallest class size
        If max_train_per_class is set: limits each class to that number
        """
        logger.info("Balancing training set...")
        
        # First, count current images per class
        class_counts = {}
        class_images = {}
        for class_name in self._class_names:
            train_class_dir = self.train_dir / class_name
            if train_class_dir.exists():
                images = list(train_class_dir.glob("*.jpg"))
                class_counts[class_name] = len(images)
                class_images[class_name] = images
            else:
                class_counts[class_name] = 0
                class_images[class_name] = []
        
        # Determine target count
        if self.max_train_per_class:
            target_count = self.max_train_per_class
            logger.info(
                _(
                    "Limiting each class to {target_count} images (max_train_per_class)"
                ).format(target_count=target_count))
        elif self.balance_train:
            # Balance to smallest class
            min_count = min(class_counts.values()) if class_counts.values() else 0
            target_count = min_count
            logger.info(
                _(
                    "Balancing training set to smallest class size: {target_count} images per "
                    "class"
                ).format(target_count=target_count))
        else:
            # Shouldn't reach here, but return early if neither option is set
            return
        
        if target_count == 0:
            self._note_dataset_issue("balance: no images found in any class")
            logger.warning(_("Cannot balance: no images found in any class"))
            return
        
        # Log current distribution
        logger.info("Current training set distribution:")
        for class_name in self._class_names:
            current_count = class_counts[class_name]
            logger.info(f"  {class_name}: {current_count} images")
        
        # Balance each class
        removed_count = defaultdict(int)
        for class_name in self._class_names:
            train_class_dir = self.train_dir / class_name
            if not train_class_dir.exists():
                continue
            
            images = class_images[class_name]
            current_count = len(images)
            
            if current_count > target_count:
                # Randomly sample to target count
                images_to_keep = random.sample(images, target_count)
                images_to_remove = set(images) - set(images_to_keep)
                
                # Remove excess images
                for image_file in images_to_remove:
                    # Remove from snapshot
                    final_path = f"train/{class_name}/{image_file.name}"
                    if self.unified_snapshot:
                        self.unified_snapshot.remove_dataset_image(final_path)
                    image_file.unlink()
                    removed_count[class_name] += 1
                
                logger.info(f"Balanced {class_name}: kept {target_count}, removed {len(images_to_remove)}")
            elif current_count < target_count:
                self._note_dataset_issue(
                    f"balance: class '{class_name}' has {current_count} images, cannot reach target {target_count}"
                )
                logger.warning(
                    _(
                        "Class '{class_name}' has only {current_count} images, cannot reach "
                        "target of {target_count}"
                    ).format(
                        class_name=class_name,
                        current_count=current_count,
                        target_count=target_count,
                    ))
            else:
                logger.info(f"Class '{class_name}' already at target count: {current_count}")
        
        # Log summary
        total_removed = sum(removed_count.values())
        if total_removed > 0:
            logger.info(
                _(
                    "Balancing complete: removed {total_removed} images total"
                ).format(total_removed=total_removed))
            logger.info(_("Final balanced training set distribution:"))
            for class_name in self._class_names:
                train_class_dir = self.train_dir / class_name
                if train_class_dir.exists():
                    final_count = len(list(train_class_dir.glob("*.jpg")))
                    logger.info(
                        _(
                            "  {class_name}: {final_count} images"
                        ).format(class_name=class_name, final_count=final_count))
        else:
            logger.info(_("No balancing needed - all classes already balanced"))

    def _resolved_test_split_mode(self) -> DatasetSplitMode:
        if self._test_split_mode_override is not None:
            return DatasetSplitMode.normalize(self._test_split_mode_override)
        pc = get_pipeline_config()
        return DatasetSplitMode.normalize(pc.get("data.test_split_mode"))

    def _resolved_test_small_class_threshold(self) -> int:
        """
        Classes with ``n_c < threshold`` use the proportional-only branch of
        :func:`modulated_test_count`. Defaults to :attr:`test_per_class` (the anchor).
        """
        if self._test_small_class_threshold_override is not None:
            return max(1, int(self._test_small_class_threshold_override))
        pc = get_pipeline_config()
        v = pc.get("data.test_small_class_threshold")
        if v is None:
            return max(1, int(self.test_per_class))
        return max(1, int(v))

    def _log_ideal_split_preview(self) -> None:
        """
        Log an approximate train/test preview from source JPEG counts.

        This assumes an ideal path where source ``*.jpg``/``*.jpeg`` files are all usable
        (no corruption/geometry moves). It is intended as an operator-facing sanity preview,
        not a strict guarantee of final counts.
        """
        mode = self._resolved_test_split_mode()
        anchor = max(1, int(self.test_per_class))
        thr = self._resolved_test_small_class_threshold()

        source_counts: Dict[str, int] = {}
        for class_name in self._class_names:
            raw_class_dir = self.raw_data_dir / class_name
            media_dir = resolve_class_media_dir(raw_class_dir, self._class_qualifying_subdir)
            if media_dir is None or not media_dir.exists():
                source_counts[class_name] = 0
                continue
            source_counts[class_name] = len(list(media_dir.glob("*.jpg"))) + len(
                list(media_dir.glob("*.jpeg"))
            )

        # Apply optional pre-split training caps in the same order as runtime behavior.
        projected_train_pool = dict(source_counts)
        if self.max_train_per_class is not None:
            cap = max(0, int(self.max_train_per_class))
            for k in projected_train_pool:
                projected_train_pool[k] = min(projected_train_pool[k], cap)
        if self.balance_train and projected_train_pool:
            target = min(projected_train_pool.values())
            for k in projected_train_pool:
                projected_train_pool[k] = min(projected_train_pool[k], target)

        projected_test: Dict[str, int] = {}
        if mode == DatasetSplitMode.DATASET_WEIGHTED:
            n_total = sum(projected_train_pool.values())
            n_nonzero = sum(1 for v in projected_train_pool.values() if v > 0)
            mean_class_size = n_total / max(1, n_nonzero)
            for class_name, n_c in projected_train_pool.items():
                projected_test[class_name] = modulated_test_count(
                    n_c,
                    n_total,
                    anchor=anchor,
                    small_class_threshold=thr,
                    mean_class_size=mean_class_size,
                )
        else:
            for class_name, n_c in projected_train_pool.items():
                projected_test[class_name] = min(anchor, n_c)

        logger.info(
            "Ideal split preview (source JPG/JPEG counts; assumes all valid): mode=%s, "
            "anchor=%s, small_class_threshold=%s, balance_train=%s, max_train_per_class=%s",
            mode.value,
            anchor,
            thr,
            bool(self.balance_train),
            self.max_train_per_class,
        )
        for class_name in self._class_names:
            source_n = source_counts.get(class_name, 0)
            pool_n = projected_train_pool.get(class_name, 0)
            test_n = projected_test.get(class_name, 0)
            train_n = max(0, pool_n - test_n)
            logger.info(
                "  preview '%s': source=%s, pre_split_pool=%s, projected_test=%s, projected_train=%s",
                class_name,
                source_n,
                pool_n,
                test_n,
                train_n,
            )

    def create_test_dataset(self) -> None:
        """Create test dataset by randomly moving files from train to test."""
        mode = self._resolved_test_split_mode()
        anchor = max(1, int(self.test_per_class))

        if mode == DatasetSplitMode.DATASET_WEIGHTED:
            thr = self._resolved_test_small_class_threshold()
            counts: Dict[str, int] = {}
            for class_name in self._class_names:
                train_class_dir = self.train_dir / class_name
                if not train_class_dir.exists():
                    counts[class_name] = 0
                    continue
                counts[class_name] = len(list(train_class_dir.glob("*.jpg")))
            n_total = sum(counts.values())
            n_nonzero = sum(1 for v in counts.values() if v > 0)
            mean_class_size = n_total / max(1, n_nonzero)
            logger.info(
                _("Creating test dataset (dataset_weighted: anchor=%s, small_class_threshold=%s, "
                "n_total=%s, mean_class_size=%s)..."),
                anchor,
                thr,
                n_total,
                mean_class_size,
            )
            if n_total < 1:
                self._note_dataset_issue("test_split: no images in train for dataset_weighted mode")
                logger.warning(_("dataset_weighted: no training images found; skipping test split"))
                return

            for class_name in self._class_names:
                train_class_dir = self.train_dir / class_name
                test_class_dir = self.test_dir / class_name
                if not train_class_dir.exists():
                    logger.warning(_("Train directory for class '%s' does not exist"), class_name)
                    continue
                test_class_dir.mkdir(exist_ok=True)
                train_images = list(train_class_dir.glob("*.jpg"))
                n_c = len(train_images)
                target = modulated_test_count(
                    n_c,
                    n_total,
                    anchor=anchor,
                    small_class_threshold=thr,
                    mean_class_size=mean_class_size,
                )
                branch = "proportional" if n_c < thr else "anchor_plus_share"
                logger.info(
                    "  class '%s': n_c=%s, target_test=%s (%s branch)",
                    class_name,
                    n_c,
                    target,
                    branch,
                )
                if target < 1:
                    continue
                if len(train_images) < target:
                    self._note_dataset_issue(
                        f"test_split: class '{class_name}' has {len(train_images)} images, fewer than target {target}"
                    )
                    logger.warning(
                        _("Not enough images in class '%s': %s available, %s needed"),
                        class_name,
                        len(train_images),
                        target,
                    )
                    selected_images = train_images
                else:
                    selected_images = random.sample(train_images, target)

                for image_file in selected_images:
                    target_path = test_class_dir / image_file.name
                    shutil.move(str(image_file), str(target_path))
                    self.stats["test_files_moved"][class_name] += 1
                    old_final_path = f"train/{class_name}/{image_file.name}"
                    if self.unified_snapshot:
                        self.unified_snapshot.update_dataset_split(old_final_path, "test")

                logger.info(
                    _("Moved %s images to test set for class '%s'"),
                    len(selected_images),
                    class_name,
                )
            return

        logger.info(_("Creating test dataset (fixed: %s items per class)..."), anchor)

        for class_name in self._class_names:
            train_class_dir = self.train_dir / class_name
            test_class_dir = self.test_dir / class_name

            if not train_class_dir.exists():
                logger.warning(
                    _(
                        "Train directory for class '{class_name}' does not exist"
                    ).format(class_name=class_name))
                continue

            test_class_dir.mkdir(exist_ok=True)

            # Get all image files in train directory
            train_images = list(train_class_dir.glob("*.jpg"))

            if len(train_images) < anchor:
                self._note_dataset_issue(
                    f"test_split: class '{class_name}' has {len(train_images)} images, fewer than test_per_class={anchor}"
                )
                logger.warning(
                    _(
                        "Not enough images in class '{class_name}': {n_train_images} available, "
                        "{anchor} needed"
                    ).format(class_name=class_name, n_train_images=len(train_images), anchor=anchor)
                )
                # Use all available images for test
                selected_images = train_images
            else:
                # Randomly select images for test set
                selected_images = random.sample(train_images, anchor)

            # Move selected images to test directory and update snapshot
            for image_file in selected_images:
                target_path = test_class_dir / image_file.name
                shutil.move(str(image_file), str(target_path))
                self.stats["test_files_moved"][class_name] += 1

                # Update snapshot: change final_path from train to test
                old_final_path = f"train/{class_name}/{image_file.name}"
                if self.unified_snapshot:
                    self.unified_snapshot.update_dataset_split(old_final_path, "test")

            logger.info(
                _(
                    "Moved {n_selected_images} images to test set for class '{class_name}'"
                ).format(n_selected_images=len(selected_images), class_name=class_name))

    def save_dataset_snapshot(self) -> None:
        """Save unified snapshot to JSON file."""
        if self.unified_snapshot:
            # Update data directory if not set
            if not self.unified_snapshot.data_directory:
                self.unified_snapshot.data_directory = str(self.data_dir)

            if self._create_dataset_step_started_at:
                set_step_errors_for_invocation(
                    self.unified_snapshot,
                    ModelBuildStepCommand.CREATE_DATASET.value,
                    self._create_dataset_step_started_at,
                    self._dataset_pipeline_issues,
                )

            # Save unified snapshot
            snapshot_path = save_unified_snapshot(self.unified_snapshot, self.data_dir, logger)
            if snapshot_path:
                logger.info(
                    _(
                        "Unified snapshot updated with dataset creation data (run_id: {run_id})"
                    ).format(run_id=self.unified_snapshot.run_id))
    
    def count_final_files(self) -> None:
        """Count final number of files in train and test directories."""
        logger.info("Counting final files...")
        
        for class_name in self._class_names:
            train_class_dir = self.train_dir / class_name
            test_class_dir = self.test_dir / class_name
            
            if train_class_dir.exists():
                train_count = len(list(train_class_dir.glob("*.jpg")))
                self.stats['final_train_counts'][class_name] = train_count
            else:
                self.stats['final_train_counts'][class_name] = 0
                
            if test_class_dir.exists():
                test_count = len(list(test_class_dir.glob("*.jpg")))
                self.stats['final_test_counts'][class_name] = test_count
            else:
                self.stats['final_test_counts'][class_name] = 0
    
    def print_summary(self) -> None:
        """Print a comprehensive summary of the operation."""
        logger.info("=" * 80)
        logger.info(_("DATASET CREATION SUMMARY"))
        logger.info("=" * 80)
        
        logger.info("\n" + _("RAW DATA STATISTICS:"))
        for class_name in self._class_names:
            count = self.stats['raw_files_found'][class_name]
            logger.info(_("  {class_name}: {count} files found").format(class_name=class_name, count=count))
        
        logger.info("\n" + _("PROCESSING STATISTICS:"))
        for class_name in self._class_names:
            copied = self.stats['files_copied'][class_name]
            corrupted = self.stats['files_removed_corrupted'][class_name]
            invalid_size = self.stats['files_moved_size'][class_name]
            invalid_dims = self.stats['files_moved_dimensions'][class_name]
            logger.info(
                _(
                    "  {class_name}: {copied} copied, {corrupted} corrupted removed, "
                    "{invalid_size} invalid file size + {invalid_dims} invalid dimensions moved "
                    "to review"
                ).format(
                    class_name=class_name,
                    copied=copied,
                    corrupted=corrupted,
                    invalid_size=invalid_size,
                    invalid_dims=invalid_dims,
                )
            )
        
        logger.info("\n" + _("TEST SET CREATION:"))
        for class_name in self._class_names:
            moved = self.stats['test_files_moved'][class_name]
            logger.info(
                _(
                    "  {class_name}: {moved} files moved to test set"
                ).format(class_name=class_name, moved=moved))
        
        logger.info("\n" + _("FINAL DATASET COUNTS:"))
        logger.info(_("Training set:"))
        for class_name in self._class_names:
            count = self.stats['final_train_counts'][class_name]
            logger.info(_("  {class_name}: {count} files").format(class_name=class_name, count=count))
        
        logger.info(_("Test set:"))
        for class_name in self._class_names:
            count = self.stats['final_test_counts'][class_name]
            logger.info(_("  {class_name}: {count} files").format(class_name=class_name, count=count))
        
        # Calculate totals
        total_train = sum(self.stats['final_train_counts'].values())
        total_test = sum(self.stats['final_test_counts'].values())
        logger.info("\n" + _("TOTALS:"))
        logger.info(_("  Training set: {total_train} files").format(total_train=total_train))
        logger.info(_("  Test set: {total_test} files").format(total_test=total_test))
        logger.info(_("  Combined: {total} files").format(total=total_train + total_test))
        
        logger.info("\n" + _("Directories created:"))
        logger.info(_("  Training: {train_dir}").format(train_dir=self.train_dir))
        logger.info(_("  Test: {test_dir}").format(test_dir=self.test_dir))
    
    def run(
        self,
        cancel_event: Optional[threading.Event] = None,
        *,
        skip_space_check: Optional[bool] = None,
    ) -> bool:
        """Main execution method. *cancel_event* is checked between steps and during long file loops."""
        self._cancel_event = cancel_event
        if skip_space_check is not None:
            self._skip_space_check = skip_space_check
        try:
            return self._run_impl()
        finally:
            self._cancel_event = None

    def _run_impl(self) -> bool:
        log_startup_info(logger, "Dataset creation process")
        logger.info(_("Raw data directory: {raw_data_dir}").format(raw_data_dir=self.raw_data_dir))
        logger.info(_("Output data directory: {data_dir}").format(data_dir=self.data_dir))
        logger.info(
            _("Test split: mode=%s, anchor (test_per_class)=%s"),
            self._resolved_test_split_mode(),
            self.test_per_class,
        )
        
        check_cancel_event(self._cancel_event)
        
        # Validate raw data directory
        if not self.raw_data_dir.exists():
            logger.error(
                _(
                    "Raw data directory does not exist: {raw_data_dir}"
                ).format(raw_data_dir=self.raw_data_dir))
            return False

        if not self._resolve_class_names():
            return False

        # Load unified snapshot
        logger.info("Loading unified snapshot...")
        search_paths = [self.raw_data_dir, self.raw_data_dir.parent, self.data_dir]
        for class_name in self._class_names:
            search_paths.append(self.raw_data_dir / class_name)
        
        self.unified_snapshot = find_unified_snapshot(search_paths, run_id=self.run_id, logger=logger)
        if self.unified_snapshot:
            logger.info(
                _(
                    "Loaded unified snapshot with run_id: {run_id}"
                ).format(run_id=self.unified_snapshot.run_id))
            logger.info(f"Total images in snapshot: {len(self.unified_snapshot.images)}")
            if not self.unified_snapshot.data_directory:
                self.unified_snapshot.data_directory = str(self.data_dir)
            if self.reset_snapshot_stages:
                n = self.unified_snapshot.reset_dataset_and_training()
                logger.info(
                    _("Cleared earlier dataset and training data from {n} snapshot record(s)").format(n=n))
        else:
            logger.error(_("No unified snapshot found! Run ``mb data convert`` (or equivalent) first to create a snapshot."))
            logger.error(_("Or provide a valid --run-id if the snapshot exists elsewhere."))
            return False

        self._create_dataset_step_started_at = datetime.now(timezone.utc).isoformat()
        self._dataset_pipeline_issues = []

        allowed, _unused = check_create_dataset_allowed(
            self.raw_data_dir,
            self.data_dir,
            snapshot=self.unified_snapshot,
            skip_space_check=self._skip_space_check,
        )
        if not allowed:
            logger.error(
                _("Insufficient disk space on the output data directory (heuristic). "
                "Free space or pass skip_space_check / --skip-space-check if you accept the risk.")
            )
            return False
        
        check_cancel_event(self._cancel_event)
        
        self._log_ideal_split_preview()

        check_cancel_event(self._cancel_event)

        # Step 1: Copy files to train directory with hash-based filenames
        self.copy_files_to_train()
        
        check_cancel_event(self._cancel_event)
        
        # Step 2: Remove corrupted images
        self.remove_corrupted_images()
        
        check_cancel_event(self._cancel_event)
        
        # Step 3: Remove invalid-sized images
        self.remove_invalid_sized_images()
        
        check_cancel_event(self._cancel_event)
        
        # Step 3.5: Balance training set if requested (before test set creation)
        if self.balance_train or self.max_train_per_class:
            self.balance_training_set()
        
        check_cancel_event(self._cancel_event)
        
        # Step 4: Create test dataset by moving files
        self.create_test_dataset()
        
        check_cancel_event(self._cancel_event)
        
        # Step 5: Count final files
        self.count_final_files()
        
        # Step 6: Save dataset snapshot
        logger.info("Saving dataset snapshot...")
        self.save_dataset_snapshot()
        
        # Step 7: Print summary
        self.print_summary()
        
        # Log completion
        total_train = sum(self.stats['final_train_counts'].values())
        total_test = sum(self.stats['final_test_counts'].values())
        message = f"Created {total_train} training and {total_test} test images"
        log_completion_info(logger, True, message)
        
        return True


def confirm_user_action(logger, args):
    # Platform-specific warning covering cases of potential external drive misdetection
    logger.info(_("Source and target directories are on the same drive."))
    logger.info(
        _("The script will use copy operations (not move) to preserve source files.")
    )
    
    import platform
    system_drive = None
    
    if platform.system() == "Windows":
        try:
            import win32api
            system_drive = win32api.GetSystemDirectory()[:2]  # Get system drive (e.g., "C:")
        except ImportError:
            # If win32api fails, assume C: on Windows
            system_drive = "C:"
    
    source_drive = Path(args.raw_data_dir).drive
    
    # If we're on the system drive, no need to confirm - user knows what they're doing
    if system_drive and source_drive.upper() == system_drive.upper():
        logger.info(
            _("Source drive {drive} is the system drive. Proceeding without confirmation.").format(
                drive=source_drive
            )
        )
        return True
    
    # Platform-specific warning about potential external drive misdetection
    if platform.system() == "Windows":
        if system_drive and source_drive.upper() != system_drive.upper():
            logger.warning(
                _("NOTE: Source drive {src} is different from system drive {sys}.").format(
                    src=source_drive, sys=system_drive
                )
            )
            logger.warning(
                _(
                    "This may indicate an external drive that failed detection. Consider whether to proceed."
                )
            )
        else:
            logger.warning(
                _(
                    "NOTE: Unable to determine system drive. If this is not your main system drive,"
                )
            )
            logger.warning(
                _(
                    "it may indicate an external drive that failed detection. Consider whether to proceed."
                )
            )
    else:
        logger.warning(
            _("NOTE: If this is not your main system drive, it may indicate an external drive")
        )
        logger.warning(_("that failed detection. Consider whether to proceed."))
    
    if getattr(args, "yes", False):
        logger.info(_("Proceeding with the same-drive operation (--yes)."))
        return True
    if sys.stdin is None or not sys.stdin.isatty():
        fail(
            logger,
            _(
                "The same-drive operation needs confirmation, but no terminal is attached. "
                "Run again with --yes to confirm it."
            ),
            code=ErrorCode.INVALID_INPUT,
        )
        return False

    response = input(_("Continue with same-drive operation? (y/N): ")).strip().lower()
    if response not in ['y', 'yes']:
        logger.info(_("Operation cancelled by user."))
        return False
    return True


if __name__ == "__main__":
    from mb.cli import run_data_subcommand_cli

    sys.exit(run_data_subcommand_cli("create-dataset"))