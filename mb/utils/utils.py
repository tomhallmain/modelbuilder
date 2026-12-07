"""Small shared helpers used by ``mb.utils`` (e.g. translations) and path utilities."""

from __future__ import annotations

import hashlib
import locale
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mb.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Windows: one filename component normally ≤ 255; legacy full path ≤ 260 without ``\\?\`` prefix.
_WIN_MAX_COMPONENT = 255
_WIN_MAX_PATH = 260


def _normalize_output_suffix(suffix: str) -> str:
    """Ensure *suffix* is a non-empty extension with a leading dot (e.g. ``.jpg``)."""
    s = suffix.strip()
    if not s:
        raise ValueError("output_suffix must be non-empty")
    return s if s.startswith(".") else f".{s}"


def _affix_suffix_char_count(output_suffix: str) -> int:
    """Characters after the stem: ``_`` + 8 hex + *output_suffix*."""
    return 1 + 8 + len(_normalize_output_suffix(output_suffix))


def _resolved_path_str(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


def _output_dirs(
    output_dir: Optional[Path], also_under_dirs: Optional[Tuple[Path, ...]]
) -> Tuple[Path, ...]:
    dirs: List[Path] = []
    if output_dir is not None:
        dirs.append(Path(output_dir))
    if also_under_dirs:
        dirs.extend(Path(x) for x in also_under_dirs)
    return tuple(dirs)


def basename_fits_path_limits(basename: str, directories: Sequence[Path]) -> bool:
    """
    Whether *basename* fits one filename component (255 characters) and, on Windows, whether
    ``directory / basename`` stays within the legacy 260-character MAX_PATH for each of
    *directories*. Windows long-path support is not detected, so on a machine that has it
    enabled this can reject a path that would have worked.
    """
    if len(basename) > _WIN_MAX_COMPONENT:
        return False
    if sys.platform != "win32":
        return True
    max_path_chars = _WIN_MAX_PATH - 1  # usable length without ``\\?\``
    return all(len(_resolved_path_str(Path(d) / basename)) <= max_path_chars for d in directories)


def windows_long_path(path: Path) -> Path:
    """
    *path* in a form Windows can open when its absolute path exceeds the legacy MAX_PATH:
    with the ``\\\\?\\`` extended-length prefix (``\\\\?\\UNC\\`` for network shares). Shorter
    paths, and every path off Windows, are returned unchanged. Use the result for file I/O
    only, not for logging, relative paths or snapshot records.
    """
    p = Path(path)
    if sys.platform != "win32":
        return p
    s = os.path.abspath(str(p))
    if len(s) <= _WIN_MAX_PATH - 1 or s.startswith("\\\\?\\"):
        return p
    if s.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + s[2:])
    return Path("\\\\?\\" + s)


def _shorten_stem_for_windows_paths(
    stem: str,
    affix: str,
    output_dirs: Tuple[Path, ...],
    output_suffix: str,
) -> str:
    """
    Trim *stem* so each ``dir / {stem}_{affix}{output_suffix}`` fits under NTFS component and MAX_PATH rules.
    """
    ext = _normalize_output_suffix(output_suffix)
    suffix = f"_{affix}{ext}"
    max_stem_by_component = _WIN_MAX_COMPONENT - len(suffix)
    stem_cur = stem[:max_stem_by_component] if len(stem) > max_stem_by_component else stem

    def fits(st: str) -> bool:
        return basename_fits_path_limits(f"{st}{suffix}", output_dirs)

    while stem_cur and not fits(stem_cur):
        stem_cur = stem_cur[:-1]
    if not fits(stem_cur):
        logger.warning(
            "Output path(s) exceed Windows MAX_PATH even with minimal stem; using shortest basename"
        )
        stem_cur = ""
    return stem_cur


def convert_output_filename(
    source_path: Path,
    *,
    output_suffix: str = ".jpg",
    output_dir: Optional[Path] = None,
    also_under_dirs: Optional[Tuple[Path, ...]] = None,
) -> str:
    """
    Basename for converted media: ``{stem}_{last_8_hex_chars_of_sha256}{output_suffix}``.

    The hash is of the UTF-8 encoding of :meth:`pathlib.Path.resolve` in POSIX form (stable
    across runs for the same file path).

    *output_suffix* is the target extension, with or without a leading dot (e.g. ``.jpg`` or ``png``).

    The stem is truncated as needed so the final name stays within a single component's
    limit (255 on Windows NTFS). On Windows, if *output_dir* and optionally *also_under_dirs*
    are given, the stem is shortened further so each full path stays below the legacy 260
    character limit (unless long paths are enabled in the environment).
    """
    ext = _normalize_output_suffix(output_suffix)
    p = Path(source_path)
    try:
        normalized = p.resolve().as_posix()
    except OSError:
        normalized = str(p)
    digest = hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()
    affix = digest[-8:]

    max_stem = _WIN_MAX_COMPONENT - _affix_suffix_char_count(ext)
    stem = p.stem[:max_stem] if len(p.stem) > max_stem else p.stem

    if sys.platform == "win32":
        dirs = _output_dirs(output_dir, also_under_dirs)
        if dirs:
            stem = _shorten_stem_for_windows_paths(stem, affix, dirs, ext)

    return f"{stem}_{affix}{ext}"


def resolve_output_basename(
    preferred: str,
    source_path: Path,
    *,
    output_dir: Optional[Path] = None,
    also_under_dirs: Optional[Tuple[Path, ...]] = None,
    output_suffix: str = ".jpg",
) -> str:
    """
    *preferred* if it fits the path limits under *output_dir* and *also_under_dirs* (see
    :func:`basename_fits_path_limits`), else :func:`convert_output_filename` for
    *source_path*: a stem shortened to fit, plus a path-hash affix that keeps the name
    unique and the same on every run, so a rerun finds and skips the existing output.
    """
    if basename_fits_path_limits(preferred, _output_dirs(output_dir, also_under_dirs)):
        return preferred
    return convert_output_filename(
        source_path,
        output_suffix=output_suffix,
        output_dir=output_dir,
        also_under_dirs=also_under_dirs,
    )


def convert_output_jpeg_filename(
    source_path: Path,
    *,
    output_dir: Optional[Path] = None,
    also_under_dirs: Optional[Tuple[Path, ...]] = None,
) -> str:
    """Basename for JPEG outputs under ``CONVERTED/``; same as :func:`convert_output_filename` with ``.jpg``."""
    return convert_output_filename(
        source_path,
        output_suffix=".jpg",
        output_dir=output_dir,
        also_under_dirs=also_under_dirs,
    )


_JPEG_SOURCE_SUFFIXES = frozenset({".jpg", ".jpeg", ".jpe"})


def plain_still_jpeg_basename(source_stem: str) -> str:
    """
    Basename ``{stem}.jpg`` for a still-image convert output, trimmed to fit one NTFS component.

    Used together with :func:`assign_still_convert_output_basenames` so one source per stem group
    can use this plain name; additional sources with the same stem use :func:`convert_output_jpeg_filename`.
    """
    if not source_stem:
        raise ValueError("plain_still_jpeg_basename requires a non-empty stem")
    max_plain_stem = _WIN_MAX_COMPONENT - len(".jpg")
    stem = source_stem[:max_plain_stem] if len(source_stem) > max_plain_stem else source_stem
    return f"{stem}.jpg"


def assign_still_convert_output_basenames(
    source_paths: Sequence[Path],
    *,
    output_dir: Optional[Path] = None,
    also_under_dirs: Optional[Tuple[Path, ...]] = None,
) -> Dict[Path, str]:
    """
    Map each still-image source path to its ``CONVERTED/`` JPEG basename.

    For each distinct :attr:`~pathlib.PurePath.stem`, **one** file (preferring an existing JPEG
    source over other extensions, then lexicographic path) is assigned ``{stem}.jpg`` (see
    :func:`plain_still_jpeg_basename`). Every other source with that stem is assigned
    :func:`convert_output_jpeg_filename` (path-hash affix) so names stay unique.

    Stems longer than a single component allows, or an empty stem, fall back to hash-only names for
    every source in that group. A plain name whose full path under *output_dir* (or
    *also_under_dirs*) is too long falls back the same way (:func:`resolve_output_basename`).
    """
    paths = list(source_paths)
    if not paths:
        return {}
    max_plain_stem = _WIN_MAX_COMPONENT - len(".jpg")
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        by_stem[p.stem].append(p)
    out: Dict[Path, str] = {}
    for stem, group in by_stem.items():
        if not stem or len(stem) > max_plain_stem:
            for p in group:
                out[p] = convert_output_jpeg_filename(
                    p, output_dir=output_dir, also_under_dirs=also_under_dirs
                )
            continue
        ranked = sorted(
            group,
            key=lambda p: (
                0 if p.suffix.lower() in _JPEG_SOURCE_SUFFIXES else 1,
                str(p),
            ),
        )
        out[ranked[0]] = resolve_output_basename(
            plain_still_jpeg_basename(stem),
            ranked[0],
            output_dir=output_dir,
            also_under_dirs=also_under_dirs,
        )
        for p in ranked[1:]:
            out[p] = convert_output_jpeg_filename(
                p, output_dir=output_dir, also_under_dirs=also_under_dirs
            )
    return out


class Utils:
    @staticmethod
    def get_default_user_language() -> str:
        try:
            loc = locale.getdefaultlocale()[0]
            if not loc:
                return "en"
            if "_" in loc:
                return loc.split("_")[0]
            return loc
        except Exception:
            return "en"


    @staticmethod
    def isdir_with_retry(path, max_retries=3, retry_delay=1.0, wake_drive=True):
        """
        Check if a path is a directory, with retry logic for sleeping external drives.
        
        On Windows, external drives may be in a sleep/standby state and report paths
        as invalid before they have time to spin up. This function retries the check
        with delays to allow the drive to wake.
        
        Args:
            path: The path to check
            max_retries: Maximum number of retry attempts (default: 3)
            retry_delay: Seconds to wait between retries (default: 1.0)
            wake_drive: If True, attempt to wake the drive by accessing its root first
            
        Returns:
            bool: True if the path is a valid directory, False otherwise
        """
        import time
        external_drive_root = Utils._get_external_drive_root(path)
        drive_root = external_drive_root if wake_drive else None
        retries = max_retries if external_drive_root else 0

        for attempt in range(retries + 1):
            # On first attempt, probe external drive root to help wake sleeping drives.
            if wake_drive and drive_root and attempt == 0:
                try:
                    os.path.exists(drive_root)
                except OSError:
                    pass  # Drive may not be accessible yet
            
            if os.path.isdir(path):
                return True
            
            if attempt < retries:
                logger.debug(f"Directory check failed for '{path}', retrying in {retry_delay}s (attempt {attempt + 1}/{retries})")
                time.sleep(retry_delay)
        
        return False

    @staticmethod
    def isfile_with_retry(path, max_retries=3, retry_delay=1.0, wake_drive=True):
        """
        Check if a path is a file, with retry logic for sleeping external drives.
        
        On Windows, external drives may be in a sleep/standby state and report paths
        as invalid before they have time to spin up. This function retries the check
        with delays to allow the drive to wake.
        
        Args:
            path: The path to check
            max_retries: Maximum number of retry attempts (default: 3)
            retry_delay: Seconds to wait between retries (default: 1.0)
            wake_drive: If True, attempt to wake the drive by accessing its root first
            
        Returns:
            bool: True if the path is a valid file, False otherwise
        """
        import time
        external_drive_root = Utils._get_external_drive_root(path)
        drive_root = external_drive_root if wake_drive else None
        retries = max_retries if external_drive_root else 0

        for attempt in range(retries + 1):
            if wake_drive and drive_root and attempt == 0:
                try:
                    os.path.exists(drive_root)
                except OSError:
                    pass
            
            if os.path.isfile(path):
                return True
            
            if attempt < retries:
                logger.debug(f"File check failed for '{path}', retrying in {retry_delay}s (attempt {attempt + 1}/{retries})")
                time.sleep(retry_delay)
        
        return False

    @staticmethod
    def user_data_dir():
        """
        Per-user directory for durable application data, by platform.

        Windows:
            %LOCALAPPDATA%
        macOS:
            ~/Library/Application Support
        Other:
            $XDG_DATA_HOME, else ~/.local/share

        The *data* location, not the cache one: XDG defines the cache directory
        as non-essential (regenerable) data, which is wrong for anything that
        cannot be reproduced, such as the encryptor's key store.

        Returns the base directory only -- callers append their own namespace.
        """
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA")
            if not base:
                base = os.path.join(os.path.expanduser("~"), "AppData", "Local")
            return base
        if sys.platform == "darwin":
            return os.path.join(os.path.expanduser("~"), "Library", "Application Support")
        xdg = os.environ.get("XDG_DATA_HOME")
        if xdg:
            return xdg
        return os.path.join(os.path.expanduser("~"), ".local", "share")

    @staticmethod
    def available_external_drives():
        """
        Writable mount points on a drive other than the system one.

        The inverse of :meth:`_get_external_drive_root`, which answers whether a
        given path is external; this answers which external paths exist. They
        share the platform conventions below, so the two are kept together --
        a drive letter or mount root recognised by one must be recognised by
        the other.

        Unwritable mounts are dropped: they are no use as a destination.
        """
        candidates = []
        if sys.platform == "win32":
            # Matches _get_external_drive_root's "E: and above" rule.
            for letter in "EFGHIJKLMNOPQRSTUVWXYZ":
                root = f"{letter}:\\"
                if os.path.isdir(root):
                    candidates.append(root)
        else:
            for root in ("/Volumes", "/media", "/run/media", "/mnt"):
                user = os.environ.get("USER") or ""
                bases = [os.path.join(root, user), root] if user else [root]
                for base in bases:
                    try:
                        entries = sorted(os.listdir(base))
                    except OSError:
                        continue
                    candidates.extend(
                        os.path.join(base, entry) for entry in entries
                        if os.path.isdir(os.path.join(base, entry))
                    )
                    break  # prefer the per-user directory when it exists
        return [path for path in candidates if os.access(path, os.W_OK)]

    @staticmethod
    def _get_external_drive_root(path):
        """
        Return an external/removable drive root for path, or None if not external.

        Windows:
            Treat drive letters E: and above as external/removable.
        Non-Windows:
            Best-effort check for common removable-media mount roots.
        """
        if not path:
            return None

        normalized = os.path.normpath(os.path.abspath(path))

        if sys.platform == "win32":
            drive = os.path.splitdrive(normalized)[0]  # e.g. "E:"
            if len(drive) == 2 and drive[1] == ":" and drive[0].isalpha():
                if drive[0].upper() >= "E":
                    return drive + os.sep
            return None

        # Common removable mount roots on macOS/Linux
        removable_roots = (
            "/Volumes",
            "/media",
            "/run/media",
            "/mnt",
        )
        for root in removable_roots:
            root_norm = os.path.normpath(root)
            if normalized == root_norm or normalized.startswith(root_norm + os.sep):
                return root_norm + os.sep

        return None
