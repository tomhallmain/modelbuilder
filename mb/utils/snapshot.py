#!/usr/bin/env python3
"""
Snapshot utilities for tracking images through the processing pipeline.
Handles creation, loading, and matching of image snapshots across different stages.
"""

import hashlib
import json
import os
import pickle
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from mb.models.types import ModelBuildStepCommand
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.logging_setup import get_logger
from mb.utils.plain_pickle import load_plain_pickle
from mb.utils.translations import _
from mb.utils.utils import windows_long_path

logger = get_logger(__name__)

# ``step_errors`` keys: use :class:`~mb.models.types.ModelBuildStepCommand` / ``.value`` for
# ``mb data`` steps and :class:`~mb.utils.constants.ModelBuilderTaskType` / ``.value`` for training.


def register_step_error(
    snapshot: "UnifiedSnapshot",
    step: str,
    run_started_at: str,
    message: str,
) -> None:
    """
    Append one error line for a pipeline *step* and invocation (*run_started_at* ISO timestamp).

    Multiple invocations of the same step append under separate *run_started_at* keys.
    """
    text = str(message).strip()
    if not text:
        return
    step_key = str(step).strip()
    ts_key = str(run_started_at).strip()
    if not step_key or not ts_key:
        return
    if step_key not in snapshot.step_errors:
        snapshot.step_errors[step_key] = {}
    if ts_key not in snapshot.step_errors[step_key]:
        snapshot.step_errors[step_key][ts_key] = []
    snapshot.step_errors[step_key][ts_key].append(text)
    snapshot.last_updated = datetime.now().isoformat()


def set_step_errors_for_invocation(
    snapshot: "UnifiedSnapshot",
    step: str,
    run_started_at: str,
    messages: Sequence[str],
) -> None:
    """
    Set the full error list for one step invocation (replaces any prior list for that key).

    Use an empty *messages* to record a completed invocation with no errors.
    """
    step_key = str(step).strip()
    ts_key = str(run_started_at).strip()
    if not step_key or not ts_key:
        return
    if step_key not in snapshot.step_errors:
        snapshot.step_errors[step_key] = {}
    cleaned = [str(m).strip() for m in messages if str(m).strip()]
    snapshot.step_errors[step_key][ts_key] = cleaned
    snapshot.last_updated = datetime.now().isoformat()


def flatten_convert_stats_errors(stats_errors: Any) -> List[str]:
    """Turn :class:`collections.defaultdict` lists from convert into snapshot-ready strings."""
    out: List[str] = []
    if not stats_errors:
        return out
    try:
        items = stats_errors.items()
    except AttributeError:
        return out
    for category, entries in items:
        if not entries:
            continue
        for item in entries:
            out.append(f"{category}: {item!r}")
    return out


# Backward-compatible alias for callers still using the older, shorter name.
register_error = register_step_error


def _posix_rel(p: Optional[str]) -> Optional[str]:
    """Normalize relative path strings for comparisons (Windows ``\\\\`` vs ``/``)."""
    if p is None:
        return None
    return str(p).replace("\\", "/")


def _coerce_loaded_step_errors(raw: Any) -> Dict[str, Dict[str, List[str]]]:
    """Validate ``step_errors`` JSON into nested step → timestamp → messages."""
    out: Dict[str, Dict[str, List[str]]] = {}
    if not isinstance(raw, dict):
        return out
    for step, inv_map in raw.items():
        sk = str(step).strip()
        if not sk or not isinstance(inv_map, dict):
            continue
        out[sk] = {}
        for ts_key, msgs in inv_map.items():
            tk = str(ts_key).strip()
            if not tk:
                continue
            if isinstance(msgs, list):
                out[sk][tk] = [str(m) for m in msgs if m is not None]
            else:
                out[sk][tk] = []
    return out


# Global cache for gather cache (lazy-loaded)
_gather_cache: Optional[Dict[str, str]] = None
_gather_cache_path: Optional[Path] = None


def is_plain_name(value: Any) -> bool:
    """Whether *value* is a single file or folder name, so joining it to a folder stays inside."""
    return (
        isinstance(value, str)
        and value.strip() not in ("", ".", "..")
        and not any(c in value for c in '/\\:\0')
    )


def generate_run_id() -> str:
    """
    Generate a unique run ID for tracking a complete pipeline run.
    
    Returns:
        Run ID string in format: YYYYMMDD_HHMMSS_<short_uuid>
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    short_uuid = str(uuid.uuid4())[:8]
    return f"{timestamp}_{short_uuid}"


def preload_gather_cache(raw_data_dir: Optional[Path] = None) -> bool:
    """
    Preload the gather cache from :mod:`mb.data.gather` if available.
    Cache is stored at raw_data/.gather_cache.pkl
    
    This should be called once before processing many files to avoid
    repeated cache loading checks in calculate_file_hash.
    
    Args:
        raw_data_dir: Optional raw_data directory path. If None, tries to infer from common locations.
        
    Returns:
        True if cache was loaded successfully, False otherwise
    """
    global _gather_cache, _gather_cache_path
    
    # Return True if already loaded
    if _gather_cache is not None:
        return True
    
    # Try to find cache file
    cache_paths = []
    if raw_data_dir:
        cache_paths.append(Path(raw_data_dir) / ".gather_cache.pkl")
    # Also try common locations
    cache_paths.extend([
        Path("raw_data/.gather_cache.pkl"),
        Path("../raw_data/.gather_cache.pkl"),
    ])
    
    for cache_path in cache_paths:
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    loaded_cache = load_plain_pickle(f)
                
                # Handle both old format (nested dict) and new format (direct hash)
                if loaded_cache:
                    first_value = next(iter(loaded_cache.values()))
                    if isinstance(first_value, dict):
                        # Old format: migrate to new format
                        new_cache = {}
                        for file_path, cache_entry in loaded_cache.items():
                            if isinstance(cache_entry, dict):
                                hash_value = cache_entry.get('hash')
                                if hash_value:
                                    new_cache[file_path] = hash_value
                        _gather_cache = new_cache
                    else:
                        # New format: use directly
                        _gather_cache = loaded_cache
                
                _gather_cache_path = cache_path
                return True
            except pickle.UnpicklingError as e:
                logger.warning(_("Skipping hash cache {path}: {err}").format(path=cache_path, err=e))
                continue
            except Exception:
                # If loading fails, continue to next path
                continue
    
    # Cache not found or failed to load
    _gather_cache = {}
    return False


def calculate_file_hash(file_path: Path, algorithm: str = 'md5', raw_data_dir: Optional[Path] = None, 
                        unified_snapshot: Optional['UnifiedSnapshot'] = None, relative_path: Optional[str] = None,
                        logger=None) -> Optional[str]:
    """
    Calculate hash of a file.
    For MD5 hashes, checks the gather cache first to avoid recalculating.
    Can use unified_snapshot to map training/dataset paths back to original paths in the cache.
    Call preload_gather_cache() before processing many files for best performance.
    
    Args:
        file_path: Path to the file
        algorithm: 'md5' or 'sha256' (case-sensitive, use lowercase)
        raw_data_dir: Optional raw_data directory path (only used if cache not preloaded)
        unified_snapshot: Optional UnifiedSnapshot to map paths back to original hashes
        relative_path: Optional relative path (e.g., 'train/coherent/sha256.jpg') for snapshot lookup
        logger: Optional logger instance for warning messages when hash calculation fails
        
    Returns:
        Hash hexdigest, or None on error (file not found, permission denied, I/O error, etc.)
    """
    # For MD5, try to use gather cache first (check global cache directly for speed)
    if algorithm == 'md5':
        # Load cache if not already loaded (fallback for backward compatibility)
        if _gather_cache is None:
            preload_gather_cache(raw_data_dir)
        
        # Map a **train/test** file (under ``data_dir``) back to the snapshot row via ``dataset.path``.
        # :mod:`mb.data.dataset` hashes ``CONVERTED`` inputs without *relative_path*; it stores MD5
        # in ``add_dataset_image``. Training snapshot passes *relative_path* here so we can return
        # ``converted.md5`` without re-reading bytes (same as create-dataset's computed MD5).
        if unified_snapshot and relative_path:
            rp = _posix_rel(relative_path)
            image_record = unified_snapshot._get_image_record_by_dataset_path(rp)
            if image_record:
                # Found the record — use stored converted MD5 (same bytes as train/test copy).
                converted_info = image_record.get('converted')
                if converted_info and isinstance(converted_info, dict):
                    converted_md5 = converted_info.get('md5')
                    if converted_md5:
                        # Return the converted hash directly - no file I/O needed!
                        return converted_md5
        
        # Try cache lookup if available (direct path matching)
        if _gather_cache:
            # Try both absolute and relative path lookups
            cached_hash = _gather_cache.get(str(file_path))
            if cached_hash:
                return cached_hash
            # Also try with resolved absolute path
            try:
                resolved_path = str(file_path.resolve())
                cached_hash = _gather_cache.get(resolved_path)
                if cached_hash:
                    return cached_hash
            except Exception:
                pass
    
    # Calculate hash if not in cache or algorithm is sha256
    try:
        if algorithm == 'sha256':
            hash_obj = hashlib.sha256()
        else:
            hash_obj = hashlib.md5()
        
        with open(windows_long_path(file_path), 'rb') as f:
            # Read in chunks for memory efficiency
            for chunk in iter(lambda: f.read(8192), b''):
                hash_obj.update(chunk)
        return hash_obj.hexdigest()
    except FileNotFoundError:
        # File was deleted between glob and hash calculation (race condition)
        if logger:
            logger.warning(_("File not found (deleted?): {file_path}").format(file_path=file_path))
        return None
    except PermissionError:
        # Permission denied - shouldn't happen but handle gracefully
        if logger:
            logger.warning(_("Permission denied reading file: {file_path}").format(file_path=file_path))
        return None
    except Exception as e:
        # Log other errors for debugging
        if logger:
            logger.warning(_("Error calculating hash for {file_path}: {e}").format(file_path=file_path, e=e))
        return None


class UnifiedSnapshot:
    """
    Unified snapshot that tracks images through the pipeline (convert, dataset, training).

    Typically persisted as ``snapshot_<run_id>.json`` under ``raw_data`` or ``data``; the
    run ID ties updates together across stages.
    
    Structure: One record per original image, with all pipeline stages nested within.
    This makes analysis easier as no joins are needed.

    Optional top-level ``training_timing`` holds wall-clock seconds for the last
    :class:`~mb.training.trainer.ModelTrainer` run that updated this snapshot (when
    ``update_snapshot`` is enabled).
    """
    
    def __init__(self, run_id: str, raw_data_dir: str, data_dir: Optional[str] = None):
        self.run_id = run_id
        self.raw_data_directory = raw_data_dir
        self.data_directory = data_dir
        self.created_timestamp = datetime.now().isoformat()
        self.last_updated = datetime.now().isoformat()
        
        # Single list: one record per original image with all stages nested
        # Keyed by original_hash for fast lookup
        self.images: Dict[str, Dict] = {}  # {original_hash: image_record}
        # Fast lookup: dataset path (train/test/...) -> original hash key in ``self.images``.
        # Keeps training integration and dataset path updates from devolving to O(n^2).
        # TODO(perf): If snapshots grow beyond practical in-memory dict size, move this lookup
        # layer to a small indexed DB (e.g. sqlite) or add an LRU-backed persistent cache so
        # training integration can stream updates without retaining the full map in RAM.
        self._dataset_path_index: Dict[str, str] = {}
        # Lookups for add_dataset_image when a converted file's MD5 is not a record key
        # (re-encoded or resized output): converted path, converted basename and original
        # stem -> first original hash in insertion order. Built lazily; ``None`` = not built.
        self._converted_path_index: Dict[str, str] = {}
        self._converted_basename_index: Dict[str, str] = {}
        self._original_stem_index: Dict[str, str] = {}
        self._converted_index_size: Optional[int] = None
        # Optional: disk space estimates (fingerprints + bytes) from :mod:`mb.space_estimate`
        self.space_estimates: Optional[Dict[str, Any]] = None
        # Optional: wall-clock training summary (set by :class:`~mb.training.trainer.ModelTrainer`)
        self.training_timing: Optional[Dict[str, Any]] = None
        # step → invocation ISO timestamp → list of error lines (see :func:`register_step_error`)
        self.step_errors: Dict[str, Dict[str, List[str]]] = {}
        # Optional deduplication duplicate groups from ``mb data deduplicate`` list/scan.
        self.deduplication_results: List[Dict[str, Any]] = []

    def _index_dataset_path(self, path: Optional[str], original_hash: str) -> None:
        key = _posix_rel(path)
        if key:
            self._dataset_path_index[key] = original_hash

    def _unindex_dataset_path(self, path: Optional[str], *, expected_hash: Optional[str] = None) -> None:
        key = _posix_rel(path)
        if not key:
            return
        if expected_hash is None:
            self._dataset_path_index.pop(key, None)
            return
        if self._dataset_path_index.get(key) == expected_hash:
            self._dataset_path_index.pop(key, None)

    def _rebuild_dataset_path_index(self) -> None:
        self._dataset_path_index.clear()
        for original_hash, image_record in self.images.items():
            dataset_info = image_record.get("dataset")
            if isinstance(dataset_info, dict):
                self._index_dataset_path(dataset_info.get("path"), original_hash)

    @staticmethod
    def _stem(basename: Optional[str]) -> str:
        return str(basename or "").rsplit(".", 1)[0]

    def _rebuild_converted_indexes(self) -> None:
        self._converted_path_index.clear()
        self._converted_basename_index.clear()
        self._original_stem_index.clear()
        for original_hash, rec in self.images.items():
            if not isinstance(rec, dict):
                continue
            converted = rec.get("converted")
            if isinstance(converted, dict):
                path_key = _posix_rel(converted.get("path"))
                if path_key:
                    self._converted_path_index.setdefault(path_key, original_hash)
                basename = converted.get("basename")
                if basename:
                    self._converted_basename_index.setdefault(basename, original_hash)
            original = rec.get("original")
            if isinstance(original, dict):
                stem = self._stem(original.get("basename"))
                if stem:
                    self._original_stem_index.setdefault(stem, original_hash)
        self._converted_index_size = len(self.images)

    def _find_by_converted(self, converted_path: str, converted_basename: str) -> Optional[str]:
        """
        Original hash of the record whose converted path matches, else whose converted
        basename matches, else whose original stem matches the converted stem.

        The indexes are rebuilt when the record count changed since they were built, or when
        a hit no longer matches its record (a record edited outside this class).
        """
        if self._converted_index_size != len(self.images):
            self._rebuild_converted_indexes()
        for attempt in range(2):
            path_key = _posix_rel(converted_path)
            oh = self._converted_path_index.get(path_key) if path_key else None
            if oh is not None:
                conv = (self.images.get(oh) or {}).get("converted")
                if isinstance(conv, dict) and _posix_rel(conv.get("path")) == path_key:
                    return oh
            else:
                oh = self._converted_basename_index.get(converted_basename)
                if oh is not None:
                    conv = (self.images.get(oh) or {}).get("converted")
                    if isinstance(conv, dict) and conv.get("basename") == converted_basename:
                        return oh
                else:
                    stem = self._stem(converted_basename)
                    oh = self._original_stem_index.get(stem) if stem else None
                    if oh is None:
                        return None
                    orig = (self.images.get(oh) or {}).get("original")
                    if isinstance(orig, dict) and self._stem(orig.get("basename")) == stem:
                        return oh
            if attempt == 0:
                self._rebuild_converted_indexes()
        return None

    def _get_image_record_by_dataset_path(self, path: Optional[str]) -> Optional[Dict[str, Any]]:
        found = self._find_by_dataset_path(path)
        return found[1] if found else None

    def record_for_dataset_path(self, path: Optional[str]) -> Optional[Dict[str, Any]]:
        """Image record whose dataset path (``train|test/<class>/<file>``) is *path*."""
        return self._get_image_record_by_dataset_path(path)

    def _find_by_dataset_path(self, path: Optional[str]) -> Optional[Tuple[str, Dict[str, Any]]]:
        """``(original_hash, record)`` whose dataset path is *path*, or ``None``."""
        key = _posix_rel(path)
        if not key:
            return None
        original_hash = self._dataset_path_index.get(key)
        if original_hash is not None:
            rec = self.images.get(original_hash)
            if rec is not None:
                return original_hash, rec
            # stale index entry
            self._dataset_path_index.pop(key, None)
        # Fallback for callers/tests that mutate ``self.images`` directly without
        # going through ``add_dataset_image`` (index not yet populated).
        for oh, rec in self.images.items():
            if not isinstance(rec, dict):
                continue
            dataset_info = rec.get("dataset")
            if not isinstance(dataset_info, dict):
                continue
            rec_path = _posix_rel(dataset_info.get("path"))
            if rec_path == key:
                self._dataset_path_index[key] = oh
                return oh, rec
        return None

    def add_pre_conversion_image(self, image_path: Path, base_dir: Path) -> bool:
        """Add an image to pre-conversion stage (creates new record)."""
        try:
            # Use raw_data_directory to help locate gather cache
            # Cache is at raw_data/.gather_cache.pkl, so if raw_data_directory is raw_data/coherent,
            # we need the parent. The _load_gather_cache function will try multiple paths.
            raw_data_dir = None
            if self.raw_data_directory:
                raw_data_path = Path(self.raw_data_directory)
                # Try parent first (most common case: raw_data/coherent -> raw_data)
                raw_data_dir = raw_data_path.parent
            image_hash = calculate_file_hash(image_path, algorithm='md5', raw_data_dir=raw_data_dir)
            if image_hash is None:
                return False
            
            relative_path = image_path.relative_to(base_dir)
            
            # Create new image record
            self.images[image_hash] = {
                'original': {
                    'basename': image_path.name,
                    'hash': image_hash,
                    'path': str(relative_path),
                    'format': image_path.suffix.lower()
                },
                'converted': None,
                'dataset': None,
                'training': None
            }
            self.last_updated = datetime.now().isoformat()
            return True
        except Exception:
            return False
    
    def add_post_conversion_image(self, class_name: str, converted_path: str, 
                                   converted_basename: str, converted_md5: str, 
                                   converted_sha256: str, original_info: Optional[Dict] = None) -> None:
        """Add an image after conversion (updates existing record)."""
        # Find the image record by original hash
        original_hash = None
        if original_info:
            original_hash = original_info.get('original_hash')
        
        # If no original_info, try to match by MD5 (file wasn't converted)
        if not original_hash:
            original_hash = converted_md5
        
        # Find or create image record
        if original_hash not in self.images:
            # Create new record if not found (shouldn't happen, but handle gracefully)
            self.images[original_hash] = {
                'original': original_info or {
                    'basename': converted_basename,
                    'hash': original_hash,
                    'path': converted_path,
                    'format': '.jpg'
                },
                'converted': None,
                'dataset': None,
                'training': None
            }
        
        # Update converted stage
        was_converted = (original_hash != converted_md5) if original_hash else None
        self.images[original_hash]['converted'] = {
            'class': class_name,
            'path': converted_path,
            'basename': converted_basename,
            'md5': converted_md5,
            'sha256': converted_sha256,
            'was_converted': was_converted
        }
        self._converted_index_size = None
        self.last_updated = datetime.now().isoformat()

    def add_dataset_image(self, class_name: str, converted_path: str, converted_basename: str,
                          converted_md5: str, converted_sha256: str, final_path: str,
                          final_basename: str) -> None:
        """
        Add an image to dataset creation stage (updates existing record).
        
        Args:
            class_name: Class name
            converted_path: Path to converted image (relative to raw_data)
            converted_basename: Basename of converted image
            converted_md5: MD5 hash of converted image
            converted_sha256: SHA256 hash of converted image
            final_path: Final path in dataset (train/class/filename or test/class/filename)
            final_basename: Final basename
        """
        # Try to find image record by MD5 hash first (works if file wasn't converted/resized)
        original_hash = None
        if converted_md5 in self.images:
            original_hash = converted_md5
        else:
            # File was re-encoded or resized: match by converted path, converted basename,
            # then original stem.
            original_hash = self._find_by_converted(converted_path, converted_basename)

        # Create new record if not found (shouldn't happen, but handle gracefully)
        if not original_hash:
            original_hash = converted_md5
            indexes_current = self._converted_index_size == len(self.images)
            self.images[original_hash] = {
                'original': {
                    'basename': converted_basename,
                    'hash': converted_md5,
                    'path': converted_path,
                    'format': '.jpg'
                },
                'converted': None,
                'dataset': None,
                'training': None
            }
            # Keep the indexes current so the next lookup doesn't rebuild them.
            if indexes_current:
                stem = self._stem(converted_basename)
                if stem:
                    self._original_stem_index.setdefault(stem, original_hash)
                self._converted_index_size = len(self.images)

        # Update dataset stage
        old_dataset = self.images[original_hash].get("dataset")
        old_path = old_dataset.get("path") if isinstance(old_dataset, dict) else None
        self.images[original_hash]['dataset'] = {
            'class': class_name,
            'path': final_path,
            'basename': final_basename,
            'sha256': converted_sha256,
            'split': 'train'  # Will be updated if moved to test
        }
        self._unindex_dataset_path(old_path, expected_hash=original_hash)
        self._index_dataset_path(final_path, original_hash)
        self.last_updated = datetime.now().isoformat()
    
    def update_dataset_split(self, final_path: str, new_split: str) -> bool:
        """Update dataset split for an image."""
        found = self._find_by_dataset_path(final_path)
        if found and isinstance(found[1].get("dataset"), dict):
            h, image_record = found
            dataset_info = image_record["dataset"]
            old_path = dataset_info.get("path")
            dataset_info['split'] = new_split
            if new_split == 'test' and isinstance(old_path, str):
                dataset_info['path'] = old_path.replace('train/', 'test/', 1)
            new_path = dataset_info.get("path")
            # Keep index synchronized with the latest split/path.
            self._unindex_dataset_path(old_path, expected_hash=h)
            self._index_dataset_path(new_path, h)
            self.last_updated = datetime.now().isoformat()
            return True
        return False
    
    def remove_dataset_image(self, final_path: str) -> bool:
        """Remove an image from dataset creation (sets dataset to None)."""
        found = self._find_by_dataset_path(final_path)
        if found and isinstance(found[1].get("dataset"), dict):
            h, image_record = found
            old_path = image_record["dataset"].get("path")
            image_record['dataset'] = None
            self._unindex_dataset_path(old_path, expected_hash=h)
            self.last_updated = datetime.now().isoformat()
            return True
        return False
    
    def reset_dataset_and_training(self) -> int:
        """
        Clear what create-dataset and training recorded, so a new dataset starts from the
        earlier stages only: every record's ``dataset`` and ``training`` stage, those steps'
        ``step_errors`` and ``training_timing``. Records that create-dataset added for files it
        could not link to an original are kept, as they cannot be told apart from originals
        that failed conversion. Returns the number of records that had either stage set.
        """
        changed = 0
        for record in self.images.values():
            if record.get("dataset") is not None or record.get("training") is not None:
                record["dataset"] = None
                record["training"] = None
                changed += 1
        self._dataset_path_index.clear()
        for step in (ModelBuildStepCommand.CREATE_DATASET.value, ModelBuilderTaskType.TRAIN.value):
            self.step_errors.pop(step, None)
        self.training_timing = None
        self.last_updated = datetime.now().isoformat()
        return changed

    def add_training_image(self, split: str, class_name: str, path: str, hash: str, basename: str) -> None:
        """
        Add an image to training stage (updates existing record).
        
        Args:
            split: 'train' or 'test'
            class_name: Class name
            path: Relative path from data directory (e.g., 'train/coherent/sha256.jpg')
            hash: MD5 hash of the image
            basename: Basename of the image file
        """
        path_key = _posix_rel(path)
        # Fast path: O(1) lookup by dataset path.
        found = False
        image_record = self._get_image_record_by_dataset_path(path_key)
        if image_record:
            # Get original and converted info from the record itself
            original = image_record.get('original', {})
            converted = image_record.get('converted', {})
            image_record['training'] = {
                'split': split,
                'class': class_name,
                'path': path_key,
                'hash': hash,
                'basename': basename,
                'original_hash': original.get('hash'),
                'original_path': original.get('path'),
                'original_format': original.get('format'),
                'was_converted': converted.get('was_converted') if converted else None
            }
            found = True
        
        # If not found by path, try to match by hash (fallback)
        if not found and hash:
            direct = self.images.get(hash)
            if direct:
                original = direct.get('original', {})
                converted = direct.get('converted', {})
                direct['training'] = {
                    'split': split,
                    'class': class_name,
                    'path': path_key,
                    'hash': hash,
                    'basename': basename,
                    'original_hash': original.get('hash'),
                    'original_path': original.get('path'),
                    'original_format': original.get('format'),
                    'was_converted': converted.get('was_converted') if converted else None
                }
                found = True
        if not found and hash:
            for image_record in self.images.values():
                original = image_record.get('original', {})
                if original.get('hash') == hash:
                    converted = image_record.get('converted', {})
                    image_record['training'] = {
                        'split': split,
                        'class': class_name,
                        'path': path_key,
                        'hash': hash,
                        'basename': basename,
                        'original_hash': original.get('hash'),
                        'original_path': original.get('path'),
                        'original_format': original.get('format'),
                        'was_converted': converted.get('was_converted') if converted else None
                    }
                    found = True
                    break
        
        if found:
            self.last_updated = datetime.now().isoformat()

    def set_deduplication_results(self, groups: Sequence[Dict[str, Any]]) -> None:
        """Store deduplication groups and mark image records as potentially duplicated."""
        cleaned_groups: List[Dict[str, Any]] = []
        path_to_group_ids: Dict[str, List[str]] = {}
        for idx, group in enumerate(groups, 1):
            if not isinstance(group, dict):
                continue
            group_hash = str(group.get("hash", "")).strip()
            files_raw = group.get("files")
            if not isinstance(files_raw, list):
                continue
            files = [str(p).strip() for p in files_raw if str(p).strip()]
            if len(files) < 2:
                continue
            group_id = f"dup_group_{idx}"
            cleaned_groups.append({"group_id": group_id, "hash": group_hash, "files": files})
            for fp in files:
                try:
                    rel = Path(fp).relative_to(Path(self.raw_data_directory)).as_posix()
                except Exception:
                    rel = str(fp).replace("\\", "/")
                path_to_group_ids.setdefault(rel, []).append(group_id)

        self.deduplication_results = cleaned_groups
        for image_record in self.images.values():
            converted = image_record.get("converted")
            if not isinstance(converted, dict):
                continue
            converted_path = converted.get("path")
            if not converted_path:
                continue
            key = str(converted_path).replace("\\", "/")
            group_ids = sorted(set(path_to_group_ids.get(key, [])))
            image_record["deduplication"] = {
                "possible_duplicate": bool(group_ids),
                "duplicate_group_ids": group_ids,
            }
        self.last_updated = datetime.now().isoformat()
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        # Convert images dict to list for JSON serialization
        images_list = list(self.images.values())
        
        # Calculate summary statistics
        total_images = len(images_list)
        converted_count = sum(1 for img in images_list if img.get('converted') is not None)
        dataset_count = sum(1 for img in images_list if img.get('dataset') is not None)
        training_count = sum(1 for img in images_list if img.get('training') is not None)
        train_count = sum(1 for img in images_list 
                         if img.get('training') and img['training'].get('split') == 'train')
        test_count = sum(1 for img in images_list 
                        if img.get('training') and img['training'].get('split') == 'test')
        dataset_train_count = sum(1 for img in images_list 
                                 if img.get('dataset') and img['dataset'].get('split') == 'train')
        dataset_test_count = sum(1 for img in images_list 
                                if img.get('dataset') and img['dataset'].get('split') == 'test')
        
        out: Dict[str, Any] = {
            'run_id': self.run_id,
            'created_timestamp': self.created_timestamp,
            'last_updated': self.last_updated,
            'raw_data_directory': self.raw_data_directory,
            'data_directory': self.data_directory,
            'images': images_list,
            'summary': {
                'total_images': total_images,
                'converted_count': converted_count,
                'dataset_count': dataset_count,
                'dataset_train_count': dataset_train_count,
                'dataset_test_count': dataset_test_count,
                'training_count': training_count,
                'training_train_count': train_count,
                'training_test_count': test_count
            }
        }
        if self.space_estimates is not None:
            out['space_estimates'] = self.space_estimates
        if self.training_timing is not None:
            out['training_timing'] = self.training_timing
        if self.step_errors:
            out['step_errors'] = self.step_errors
        if self.deduplication_results:
            out["deduplication_results"] = self.deduplication_results
        return out
    
    def save(self, output_path: Path) -> bool:
        """
        Save unified snapshot to JSON file.

        Writes a temporary file in the same folder, then replaces *output_path* with it, so a
        failed write (e.g. a full disk) leaves an existing snapshot intact. The temporary
        name doesn't match ``snapshot_*.json``, so snapshot lookups never load a partial file.
        """
        tmp_path = output_path.with_name(f".{output_path.name}.tmp")
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp_path, 'w', encoding='utf-8') as f:
                json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, output_path)
            return True
        except Exception as e:
            logger.warning(
                _("Could not save unified snapshot to {path}: {e}").format(path=output_path, e=e))
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False
    
    @classmethod
    def load(cls, snapshot_path: Path, *, silent: bool = False) -> Optional['UnifiedSnapshot']:
        """Load unified snapshot from JSON file."""
        if not silent:
            logger.info(f"Loading unified snapshot from: {snapshot_path}")
        if not snapshot_path.exists():
            return None
        
        try:
            with open(snapshot_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # The run ID becomes part of the file name when the snapshot is saved again.
            if not is_plain_name(data['run_id']):
                logger.warning(
                    _("Ignoring snapshot {path}: its run ID is not a valid file name").format(
                        path=snapshot_path))
                return None

            snapshot = cls(
                run_id=data['run_id'],
                raw_data_dir=data['raw_data_directory'],
                data_dir=data.get('data_directory')
            )
            snapshot.created_timestamp = data.get('created_timestamp', snapshot.created_timestamp)
            snapshot.last_updated = data.get('last_updated', snapshot.last_updated)
            
            # Convert images list back to dict keyed by original hash
            images_list = data.get('images', [])
            for img_record in images_list:
                original_hash = img_record.get('original', {}).get('hash')
                if original_hash:
                    snapshot.images[original_hash] = img_record
            snapshot._rebuild_dataset_path_index()

            se = data.get('space_estimates')
            snapshot.space_estimates = se if isinstance(se, dict) else None
            tt = data.get('training_timing')
            snapshot.training_timing = tt if isinstance(tt, dict) else None

            se = data.get("step_errors")
            if isinstance(se, dict):
                snapshot.step_errors = _coerce_loaded_step_errors(se)
            else:
                snapshot.step_errors = {}

            dr = data.get("deduplication_results")
            if isinstance(dr, list):
                snapshot.deduplication_results = dr
            else:
                snapshot.deduplication_results = []

            return snapshot
        except Exception:
            return None


def get_potentially_duplicated_items(snapshot: UnifiedSnapshot) -> List[Dict[str, Any]]:
    """Flatten snapshot entries that were marked as possible duplicates."""
    results: List[Dict[str, Any]] = []
    raw_root = Path(snapshot.raw_data_directory)
    for original_hash, image_record in snapshot.images.items():
        dedup = image_record.get("deduplication")
        converted = image_record.get("converted")
        if not isinstance(dedup, dict) or not dedup.get("possible_duplicate"):
            continue
        if not isinstance(converted, dict):
            continue
        rel_path = str(converted.get("path") or "").strip()
        if not rel_path:
            continue
        results.append(
            {
                "original_hash": original_hash,
                "class_name": converted.get("class"),
                "converted_basename": converted.get("basename"),
                "converted_path": rel_path,
                "absolute_converted_path": str(raw_root / Path(rel_path)),
                "duplicate_group_ids": list(dedup.get("duplicate_group_ids") or []),
            }
        )
    return results


def get_duplicate_review_context_from_raw_data_dir(
    raw_data_dir: Path,
    *,
    run_id: Optional[str] = None,
    logger=None,
) -> tuple[Optional[UnifiedSnapshot], List[Dict[str, Any]]]:
    """
    Load the unified snapshot under *raw_data_dir* and build duplicate-resolver rows.

    Returns ``(None, [])`` when no loadable snapshot exists. When a snapshot exists
    but nothing was flagged for review, returns ``(snapshot, [])``.
    """
    rid = (run_id or "").strip() or None
    root = Path(raw_data_dir)
    snap = find_unified_snapshot([root], run_id=rid, logger=logger)
    if snap is None:
        return None, []
    return snap, get_potentially_duplicated_items(snap)


def find_latest_unified_snapshot_path(
    search_paths: List[Path], *, quiet: bool = False
) -> Optional[Path]:
    """
    Return the path to the **newest** ``snapshot_*.json`` (by file mtime) under any of
    *search_paths*, or ``None`` if none exist.
    """
    if not quiet:
        logger.info("Finding latest unified snapshot path…")
    candidates: List[Path] = []
    for d in search_paths:
        try:
            p = Path(d)
        except TypeError:
            continue
        if p.is_dir():
            try:
                candidates.extend(p.glob("snapshot_*.json"))
            except OSError:
                continue
    if not candidates:
        return None

    def _mtime_key(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return -1.0

    try:
        return max(candidates, key=_mtime_key)
    except ValueError:
        return None


def run_id_from_latest_unified_snapshot(
    search_paths: List[Path], *, quiet: bool = False
) -> Optional[str]:
    """
    Return a ``run_id`` for the newest ``snapshot_*.json`` by mtime among *search_paths*
    (same rule as :func:`find_latest_unified_snapshot_path`).

    Prefers :class:`UnifiedSnapshot` JSON content; if that fails, uses the filename
    stem after the ``snapshot_`` prefix.
    """
    path = find_latest_unified_snapshot_path(search_paths, quiet=quiet)
    if path is None:
        return None
    snap = UnifiedSnapshot.load(path, silent=True)
    if snap is not None:
        return snap.run_id
    stem = path.stem
    prefix = "snapshot_"
    if stem.startswith(prefix) and len(stem) > len(prefix):
        return stem[len(prefix) :]
    return None


def format_latest_unified_snapshot_summary(search_paths: List[Path]) -> str:
    """
    Short multi-line summary for UI (absolute path, run id, image count, last updated).

    Uses :func:`find_latest_unified_snapshot_path`; reads JSON on success.
    """
    path = find_latest_unified_snapshot_path(search_paths)
    if path is None or not path.exists():
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return str(path.resolve())
    rid = data.get("run_id", "?")
    lu = str(data.get("last_updated") or "")[:22]
    summary = data.get("summary") or {}
    n = summary.get("total_images")
    if n is None and isinstance(data.get("images"), list):
        n = len(data["images"])
    lines = [
        str(path.resolve()),
        f"run_id: {rid}",
        f"last_updated: {lu}",
        f"images: {n if n is not None else '?'}",
    ]
    return "\n".join(lines)


def find_unified_snapshot(search_paths: List[Path], run_id: Optional[str] = None, logger=None) -> Optional[UnifiedSnapshot]:
    """
    Find and load unified snapshot by run ID or latest.
    
    Args:
        search_paths: List of directories to search
        run_id: Optional run ID to find specific snapshot
        logger: Optional logger for messages
        
    Returns:
        UnifiedSnapshot instance, or None if not found
    """
    for search_path in search_paths:
        if not search_path.exists():
            continue
        
        if run_id:
            # Look for specific run ID
            snapshot_path = search_path / f"snapshot_{run_id}.json"
            if snapshot_path.exists():
                snapshot = UnifiedSnapshot.load(snapshot_path, silent=True)
                if snapshot:
                    if logger:
                        logger.info(f"Loaded unified snapshot with run_id {run_id} from: {snapshot_path}")
                    return snapshot
        else:
            # Look for latest snapshot
            snapshot_files = sorted(search_path.glob("snapshot_*.json"))
            if snapshot_files:
                # Try to load the most recent one
                for snapshot_path in reversed(snapshot_files):
                    snapshot = UnifiedSnapshot.load(snapshot_path, silent=True)
                    if snapshot:
                        if logger:
                            logger.info(f"Loaded unified snapshot with run_id {snapshot.run_id} from: {snapshot_path}")
                        return snapshot
    
    if logger:
        logger.info("No unified snapshot found")
    return None


def find_loadable_unified_snapshot_path_for_run_id(
    search_paths: List[Path], run_id: str
) -> Optional[Path]:
    """
    Return the path to the first ``snapshot_<run_id>.json`` under *search_paths* (in order)
    that :meth:`UnifiedSnapshot.load` accepts, or ``None`` if none found.

    Used by the Data page to mirror :func:`find_unified_snapshot` without logging on failure.
    """
    for search_path in search_paths:
        if not search_path.exists():
            continue
        candidate = search_path / f"snapshot_{run_id}.json"
        if not candidate.is_file():
            continue
        if UnifiedSnapshot.load(candidate, silent=True) is not None:
            return candidate
    return None


def save_unified_snapshot(snapshot: UnifiedSnapshot, output_dir: Path, logger=None) -> Optional[Path]:
    """
    Save unified snapshot with run ID filename.
    
    Args:
        snapshot: UnifiedSnapshot instance to save
        output_dir: Directory to save snapshot
        logger: Optional logger for messages
        
    Returns:
        Path where snapshot was saved, or None on failure
    """
    snapshot_path = output_dir / f"snapshot_{snapshot.run_id}.json"
    if snapshot.save(snapshot_path):
        if logger:
            logger.info(_("Unified snapshot saved to: {snapshot_path}").format(snapshot_path=snapshot_path))
        return snapshot_path
    return None
