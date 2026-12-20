#!/usr/bin/env python3
"""
Move raw source files into the class their converted JPEG now lives in.

Relabelling by moving JPEGs between ``<raw_data>/<class>/CONVERTED/`` folders leaves the
source files they were converted from (and any backup copies of them) under the old class.
This script takes the converted folders as the truth (``CONVERTED``, legacy ``JPEG_IMAGES``
and ``small_images_review``, where deduplicate moves small converted images), finds the
converted file each source produced, and moves the source into that file's class. It does
this for every ``--source-root``: the local raw data dir, a backup with the same
``<class>/...`` layout, and so on.

A source is matched to its converted file by the names ``mb data convert`` gives
(``mb.utils.utils.assign_still_convert_output_basenames``): ``{stem}.jpg`` for one source
per stem in a class, ``{stem}_{8 hex}.jpg`` for the others and for video/GIF frames, the hex
being a hash of the source's resolved path at conversion time. For a root other than
``--converted-root`` that hash is computed from the same relative path under
``--converted-root`` and under each ``--alt-source-root`` (e.g. the drive a linked raw dir
pointed to during conversion). With ``--snapshot``, a source with no name match is looked
up by its recorded ``<class>/<rel>`` path, then by MD5, and a cross-class move is checked
against the converted name recorded for its path, then against the converted MD5. The MD5
steps read file contents and are skipped with ``--no-hash``.

Per source the plan says one of:
    stay        its converted file is in its own class
    move        its converted file is in exactly one other class
    duplicate   another source with identical bytes (by MD5) already holds that
                class/converted file, or it has no converted file but a same-class source
                with identical bytes has one; moved to ``<source root>_quarantine``, but only
                once that identical copy is sure to stay or move into the right class
    same_class_duplicate  a duplicate whose kept copy is in its own class; left in place
    conflict    another source with different bytes, or one that could not be read, claims
                the same converted file or destination; left in place
    ambiguous   converted files with its name are in several other classes; left in place
    verify_failed  the snapshot links it to a different converted file
    orphan      no converted file found (deleted, failed conversion, ...); left in place
                unless ``--orphans quarantine``

Dry run by default: writes ``relabel_plan_<time>.csv`` to ``--report-dir`` and prints a
summary. ``--apply`` also performs it and writes ``relabel_applied_<time>.csv``, which the
``undo`` command reverses.

``--notes`` (on ``sync``) also checks hand-kept relabelling notes against the result: it
writes ``relabel_notes_audit_<time>.csv`` with, per note, whether the converted folders match
it now (``status``) and whether the plan puts the note's source where the note says
(``plan``, ``plan_check``). It changes nothing; it is for finding notes that the converted
folders or the plan disagree with. ``audit-notes`` runs only the first check, without a plan.

Usage:
    python scripts/relabel_sources_from_converted.py sync --converted-root raw_data
    python scripts/relabel_sources_from_converted.py sync --converted-root raw_data \\
        --source-root raw_data --source-root /path/to/backup/raw_data \\
        --class-map /path/to/backup/raw_data <class>=<folder> [<class>=<folder> ...] \\
        --seed-map <class>=/path/to/seeds/<class> [<class>=<folder> ...] \\
        --snapshot /path/to/snapshot_<run_id>.json --no-hash \\
        --notes /path/to/notes.txt /path/to/file_action_history.csv \\
        [--apply]
    python scripts/relabel_sources_from_converted.py undo relabel_applied_<time>.csv --apply
    python scripts/relabel_sources_from_converted.py audit-notes --converted-root raw_data \\
        /path/to/notes.txt /path/to/file_action_history.csv

``--class-map`` is only needed for a root whose class folders are named differently from
those under ``--converted-root``.

``--seed-map CLASS=FOLDER ...`` names a flat folder per class holding copies of converted
files (generation seeds) taken before the converted files were moved. A seed is tied to its
original by class name and converted file name only (no content check), using the plan for
``--converted-root`` (or the first ``--source-root``). For each original the plan moves:
    seed_replace      the seed folder of the class it moves into holds its converted copy and
                      the original is a single-frame image other than JPEG (a video or
                      multi-frame image keeps its JPEG frame): the original is copied in
                      and the converted copy moved to ``<seed folder>_quarantine``
    seed_original_present  that seed folder already holds the original; nothing is changed
    seed_unreadable   the original's frame count could not be read; left alone
    seed_needs_move   the seed folder of the class it leaves holds its converted copy or the
                      original; only reported, never moved
    seed_conflict     two originals would be copied to the same name, or the seed folder is
                      shared with a class that also has a converted file of that name; left alone
Classes may share a seed folder. A move between two classes sharing one leaves the seed where
it is, so only the move-in side applies.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from mb.data.class_layout import (
    CONVERTED_MEDIA_SUBDIR,
    LEGACY_CONVERTED_MEDIA_SUBDIR,
    POST_CONVERT_SUBDIR_NAMES,
    VISUAL_MEDIA_REVIEW_SUBDIR,
)
from mb.data.media_utils import pil_frame_count
from mb.utils.translations import _
from mb.utils.utils import windows_long_path

SMALL_REVIEW_SUBDIR = "small_images_review"
CONVERTED_LOCATIONS = (CONVERTED_MEDIA_SUBDIR, LEGACY_CONVERTED_MEDIA_SUBDIR, SMALL_REVIEW_SUBDIR)
NON_SOURCE_SUBDIRS = frozenset(POST_CONVERT_SUBDIR_NAMES | {SMALL_REVIEW_SUBDIR})
NON_CLASS_DIRS = frozenset({"rejected", SMALL_REVIEW_SUBDIR})
# Defaults of data.image_types / data.video_types in mb/config/default_pipeline.yaml.
DEFAULT_STILL_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".gif",
                          ".heic", ".avif")
DEFAULT_VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", ".wmv", ".mov", ".flv")
TMP_RENAME_SUFFIX = ".relabel-tmp"
QUARANTINE_SUFFIX = "_quarantine"

PLAN_FIELDS = ["root", "class", "class_dir", "rel_path", "action", "target_class", "converted_name",
               "converted_classes", "matched_by", "verified", "dst", "seed_file", "detail"]
LOG_FIELDS = ["step", "root", "action", "src", "dst", "status", "detail"]


# --------------------------------------------------------------------------- helpers

def _norm_suffixes(values: Iterable[str]) -> frozenset:
    return frozenset(v.lower() if v.startswith(".") else "." + v.lower() for v in values)


class Fingerprints:
    """
    Cached file MD5s. :meth:`same` (duplicate vs conflict for sources that share a converted
    file or destination) always hashes; *allow_md5* only gates snapshot MD5 lookups, which can
    cover every source without a name or path match.
    """

    def __init__(self, allow_md5: bool) -> None:
        self.allow_md5 = allow_md5
        self._md5: Dict[Path, Optional[str]] = {}

    def md5(self, path: Path) -> Optional[str]:
        if path not in self._md5:
            h = hashlib.md5()
            try:
                with open(windows_long_path(path), "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                self._md5[path] = h.hexdigest()
            except OSError:
                self._md5[path] = None
        return self._md5[path]

    def same(self, a: Path, b: Path) -> bool:
        """Whether *a* and *b* have identical bytes; an unreadable file matches nothing."""
        ka = self.md5(a)
        return ka is not None and ka == self.md5(b)

    @staticmethod
    def duplicate_detail(other: Path) -> str:
        return _("identical copy of {other}").format(other=other)

    def conflict_detail(self, path: Path, other: Path) -> str:
        if self.md5(path) is None or self.md5(other) is None:
            return _("could not read {path} or {other} to compare them").format(
                path=path, other=other)
        return _("differs from {other}, which has the same converted file or destination").format(
            other=other)


def discover_classes(converted_root: Path, explicit: Optional[Sequence[str]]) -> List[str]:
    if explicit:
        # On-disk spelling, since the converted names hash the path with its real casing.
        on_disk = {d.name.casefold(): d.name for d in converted_root.iterdir() if d.is_dir()}
        return [on_disk.get(c.casefold(), c) for c in explicit]
    return sorted(
        d.name for d in converted_root.iterdir()
        if d.is_dir() and d.name not in NON_CLASS_DIRS and not d.name.startswith(".")
        and any((d / loc).is_dir() for loc in CONVERTED_LOCATIONS)
    )


def class_uses_subdirs(class_dir: Path) -> bool:
    """Whether ``mb data convert`` reads this class's sources from subfolders (else top level)."""
    try:
        return any(d.is_dir() and d.name not in NON_SOURCE_SUBDIRS for d in class_dir.iterdir())
    except OSError:
        return False


def scan_class_sources(class_dir: Path, suffixes: frozenset) -> Dict[Path, int]:
    """
    Source files where ``mb data convert`` looks (all subfolders if any, else the top level),
    with their sizes. On Windows the size comes with the directory listing, so it costs no
    extra file access.
    """
    out: Dict[Path, int] = {}
    if not class_dir.is_dir():
        return out

    def take_files(entries: Iterable[os.DirEntry]) -> None:
        for e in entries:
            if e.is_file() and os.path.splitext(e.name)[1].lower() in suffixes:
                out[Path(e.path)] = e.stat().st_size

    def walk(d: str) -> None:
        with os.scandir(d) as it:
            entries = list(it)
        take_files(entries)
        for e in entries:
            if e.is_dir(follow_symlinks=False) and e.name not in NON_SOURCE_SUBDIRS:
                walk(e.path)

    with os.scandir(class_dir) as it:
        top = list(it)
    subdirs = [e for e in top if e.is_dir() and e.name not in NON_SOURCE_SUBDIRS]
    if subdirs:
        for e in subdirs:
            walk(e.path)
    else:
        take_files(top)
    return dict(sorted(out.items()))


def build_converted_index(converted_root: Path, classes: Sequence[str]) -> Dict[str, Dict[str, Path]]:
    """Casefolded converted basename -> {class: path}."""
    index: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for cls in classes:
        for loc in CONVERTED_LOCATIONS:
            d = converted_root / cls / loc
            if not d.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(d):
                for f in filenames:
                    index[f.casefold()].setdefault(cls, Path(dirpath) / f)
    return index


@dataclass
class SnapshotIndex:
    """
    Converted basename per original from a unified snapshot, by the original's path relative
    to the raw data dir (``<class>/<rel>``; no file access needed) and by original MD5.

    Snapshot records are keyed by original MD5, so of several byte-identical originals only
    one keeps its path; the others have no path entry.
    """

    by_path: Dict[str, str]                                   # path key -> casefolded basename
    # Original MD5 -> (converted basename, converted MD5, original path as recorded).
    by_md5: Dict[str, Tuple[Optional[str], Optional[str], str]]

    @staticmethod
    def path_key(cls: str, rel: Path) -> str:
        return f"{cls}/{rel.as_posix()}".casefold()

    @classmethod
    def load(cls, path: Path) -> "SnapshotIndex":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        by_path: Dict[str, str] = {}
        by_md5: Dict[str, Tuple[Optional[str], Optional[str], str]] = {}
        for rec in data.get("images", []):
            orig = rec.get("original") or {}
            conv = rec.get("converted") or {}
            if not conv or not conv.get("basename"):
                continue
            if orig.get("path"):
                by_path[orig["path"].replace("\\", "/").casefold()] = conv["basename"].casefold()
            key = orig.get("hash") or orig.get("original_hash")
            if key:
                by_md5[key] = (conv["basename"], conv.get("md5"), orig.get("path") or "")
        return cls(by_path=by_path, by_md5=by_md5)

    def match(self, row: "Row", index: Dict[str, Dict[str, Path]],
              fp: Fingerprints) -> Tuple[Dict[str, Path], str, str]:
        """
        ``(hits, matched_by, detail)`` for a source with no name match: by recorded path, then
        by MD5 when allowed. With no hits, *detail* says what the snapshot does know about it,
        to help explain the orphan.
        """
        notes: List[str] = []
        name = self.by_path.get(self.path_key(row.cls, row.rel))
        if name:
            hits = dict(index.get(name, {}))
            if hits:
                return hits, "snapshot_path", ""
            notes.append(_("snapshot: converted as {name}, which is in no converted folder now").format(
                name=name))
        else:
            notes.append(_("snapshot: no record for this path"))
        if fp.allow_md5:
            rec = self.by_md5.get(fp.md5(row.path) or "")
            if rec and rec[0]:
                twin = rec[2] if rec[2] and rec[2].replace("\\", "/").casefold() != \
                    self.path_key(row.cls, row.rel) else ""
                hits = dict(index.get(rec[0].casefold(), {}))
                if hits:
                    detail = _("same bytes as {twin}").format(twin=twin) if twin else ""
                    return hits, "snapshot_md5", detail
                notes.append(_("snapshot by MD5: converted as {name}, which is in no converted "
                               "folder now").format(name=rec[0]))
                if twin:
                    notes.append(_("same bytes as {twin}").format(twin=twin))
            else:
                notes.append(_("snapshot: no record for its MD5"))
        return {}, "", "; ".join(notes)


# Convert output naming from mb.utils.utils (convert_output_filename,
# assign_still_convert_output_basenames, basename_fits_path_limits), reimplemented to take
# already-resolved paths: mb's versions call Path.resolve() several times per name, which
# on Windows queries the filesystem each time (and walks up the parents of paths that do not
# exist), far too slow for hundreds of thousands of files. Paths here are a root resolved once
# plus names from directory listings, which equals resolve() unless a link or junction sits
# below the root. Keep in step with those functions.
_MAX_COMPONENT = 255
_MAX_PATH_CHARS = 259           # Windows MAX_PATH without the trailing NUL
_JPEG_SOURCE_SUFFIXES = frozenset({".jpg", ".jpeg", ".jpe"})


def _fits(basename: str, dirs: Sequence[str]) -> bool:
    if len(basename) > _MAX_COMPONENT:
        return False
    if sys.platform != "win32":
        return True
    return all(len(d) + 1 + len(basename) <= _MAX_PATH_CHARS for d in dirs)


def hash_name(resolved_source: Path, dirs: Sequence[str]) -> str:
    """``{stem}_{last 8 hex of sha256(resolved path)}.jpg``, stem trimmed to fit under *dirs*."""
    digest = hashlib.sha256(
        resolved_source.as_posix().encode("utf-8", errors="replace")).hexdigest()
    suffix = f"_{digest[-8:]}.jpg"
    stem = resolved_source.stem[:_MAX_COMPONENT - len(suffix)]
    if sys.platform == "win32" and dirs:
        room = min(_MAX_PATH_CHARS - len(d) - 1 for d in dirs) - len(suffix)
        stem = stem[:max(0, room)]
    return f"{stem}{suffix}"


def assign_names(resolved_sources: Sequence[Path], out_dir: str) -> Dict[Path, str]:
    """Per stem, ``{stem}.jpg`` for the first source (JPEGs first, then by path), hash names for the rest."""
    by_stem: Dict[str, List[Path]] = defaultdict(list)
    for p in resolved_sources:
        by_stem[p.stem].append(p)
    out: Dict[Path, str] = {}
    for stem, group in by_stem.items():
        if not stem or len(stem) > _MAX_COMPONENT - len(".jpg"):
            for p in group:
                out[p] = hash_name(p, (out_dir,))
            continue
        ranked = sorted(group, key=lambda p: (0 if p.suffix.lower() in _JPEG_SOURCE_SUFFIXES else 1,
                                              str(p)))
        plain = f"{stem}.jpg"
        out[ranked[0]] = plain if _fits(plain, (out_dir,)) else hash_name(ranked[0], (out_dir,))
        for p in ranked[1:]:
            out[p] = hash_name(p, (out_dir,))
    return out


def expected_converted_names(
    s: "Settings",
    cls: str,
    rels: Sequence[Path],
) -> Dict[Path, Tuple[Set[str], Optional[str], Optional[str]]]:
    """
    For each source (relative to its class dir): ``(strong, weak, assigned)`` casefolded names.
    The converted root and alt roots in *s* must already be resolved.

    *strong* holds the name convert assigns for the class's current source set plus the
    path-hash names under the converted root and each alt root (in that root's folder for
    *cls*). *weak* is ``{stem}.jpg`` when no other source in the class was assigned it; a
    source can hold it after the source set changed since conversion. *assigned* is the name
    convert would give it now.
    """
    converted_root, video_suffixes = s.converted_root, s.video_suffixes
    out_dir = str(converted_root / cls / CONVERTED_MEDIA_SUBDIR)
    still_dirs = (out_dir,)
    visual_dirs = (out_dir, str(converted_root / cls / VISUAL_MEDIA_REVIEW_SUBDIR))
    local = {rel: converted_root / cls / rel for rel in rels}
    still = [p for p in local.values() if p.suffix.lower() not in video_suffixes]
    assigned = assign_names(still, out_dir)
    owner_of = {name.casefold(): p for p, name in assigned.items()}

    result: Dict[Path, Tuple[Set[str], Optional[str], Optional[str]]] = {}
    for rel, p in local.items():
        suffix = p.suffix.lower()
        is_video = suffix in video_suffixes
        strong: Set[str] = set()
        own = assigned.get(p)
        if own:
            strong.add(own.casefold())
        for base in (converted_root, *s.alt_roots):
            q = s.class_dir(base, cls) / rel
            if not is_video:
                strong.add(hash_name(q, still_dirs).casefold())
            if is_video or suffix == ".gif":
                strong.add(hash_name(q, visual_dirs).casefold())
        if is_video:
            own = hash_name(p, visual_dirs)
        weak = None
        stem = p.stem
        if not is_video and stem:
            plain = f"{stem[:_MAX_COMPONENT - len('.jpg')]}.jpg".casefold()
            if plain not in strong and owner_of.get(plain, p) == p:
                weak = plain
        result[rel] = (strong, weak, own)
    return result


# --------------------------------------------------------------------------- planning

@dataclass
class Row:
    root: Path
    cls: str               # class name as under the converted root
    rel: Path
    class_dir: Path = Path()   # this root's folder for *cls* (see --class-map)
    size: int = -1
    # For a duplicate: the identical source kept in its place, or None when that is a file at
    # the move destination that was not scanned as a source (it stays in *target_class*).
    keeper: Optional["Row"] = None
    action: str = ""
    target_class: str = ""
    converted: Optional[Path] = None   # matched converted file in target (or own) class
    converted_classes: List[str] = field(default_factory=list)
    matched_by: str = ""
    verified: str = ""
    dst: Optional[Path] = None
    detail: str = ""

    @property
    def path(self) -> Path:
        return self.class_dir / self.rel

    def as_csv(self) -> Dict[str, str]:
        return {
            "root": str(self.root), "class": self.cls, "class_dir": self.class_dir.name,
            "rel_path": str(self.rel),
            "action": self.action, "target_class": self.target_class,
            "converted_name": self.converted.name if self.converted else "",
            "converted_classes": ";".join(self.converted_classes),
            "matched_by": self.matched_by, "verified": self.verified,
            "dst": str(self.dst) if self.dst else "", "detail": self.detail,
        }


@dataclass
class Settings:
    converted_root: Path
    classes: List[str]
    alt_roots: List[Path]
    still_suffixes: frozenset
    video_suffixes: frozenset
    fallback_subdir: str
    orphans: str
    # Per resolved root: class name (as under the converted root) -> that root's folder name.
    class_dirs: Dict[Path, Dict[str, str]] = field(default_factory=dict)

    def class_dir(self, root: Path, cls: str) -> Path:
        return root / self.class_dirs.get(root, {}).get(cls, cls)

    @staticmethod
    def quarantine_root(root: Path) -> Path:
        """
        ``<root>_quarantine`` beside *root*: unique per root, on the root's drive (so a move is
        a rename), and only a short suffix longer than the paths it mirrors.
        """
        return root.parent / f"{root.name or 'root'}{QUARANTINE_SUFFIX}"


def match_source(
    row: Row,
    strong: Set[str],
    weak: Optional[str],
    index: Dict[str, Dict[str, Path]],
    snapshot: Optional[SnapshotIndex],
    fp: Fingerprints,
) -> Dict[str, Path]:
    hits: Dict[str, Path] = {}
    for name in strong:
        hits.update(index.get(name, {}))
    row.matched_by = "name" if hits else ""
    if not hits and weak:
        hits = dict(index.get(weak, {}))
        row.matched_by = "plain_name" if hits else ""
    if not hits and snapshot is not None:
        hits, row.matched_by, row.detail = snapshot.match(row, index, fp)
    return hits


def snapshot_verdicts(row: Row, hits: Dict[str, Path], snapshot: Optional[SnapshotIndex],
                      fp: Fingerprints) -> Dict[str, str]:
    """
    Per candidate class: ``yes``/``no`` whether the snapshot links this source to that converted
    file, ``unknown`` if it has no entry for the source, ``n/a`` without a snapshot. Checks the
    recorded name for the source's path first; compares MD5s only when that leaves no single
    ``yes`` and hashing is allowed.
    """
    if snapshot is None:
        return {c: "n/a" for c in hits}
    expected = snapshot.by_path.get(SnapshotIndex.path_key(row.cls, row.rel))
    verdicts = {c: ("unknown" if not expected else "yes" if p.name.casefold() == expected else "no")
                for c, p in hits.items()}
    if list(verdicts.values()).count("yes") == 1 or not fp.allow_md5:
        return verdicts
    rec = snapshot.by_md5.get(fp.md5(row.path) or "")
    expected_md5 = rec[1] if rec else None
    if not expected_md5:
        return verdicts
    return {c: "yes" if fp.md5(p) == expected_md5 else "no" for c, p in hits.items()}


def decide(row: Row, hits: Dict[str, Path], snapshot: Optional[SnapshotIndex],
           fp: Fingerprints) -> None:
    row.converted_classes = sorted(hits)
    if not hits:
        row.action = "orphan"
        return
    if row.cls in hits:
        row.action = "stay"
        row.target_class = row.cls
        row.converted = hits[row.cls]
        return
    verdicts = snapshot_verdicts(row, hits, snapshot, fp)
    if len(hits) == 1:
        (cls, conv), = hits.items()
        row.target_class, row.converted, row.verified = cls, conv, verdicts[cls]
        row.action = "verify_failed" if verdicts[cls] == "no" else "move"
        return
    good = [c for c, v in verdicts.items() if v == "yes"]
    if len(good) == 1:
        row.target_class, row.converted, row.verified = good[0], hits[good[0]], "yes"
        row.action = "move"
    else:
        row.action = "ambiguous"


def destination(root: Path, row: Row, s: Settings, uses_subdirs: Dict[Path, bool]) -> Path:
    """Path in the target class that ``mb data convert`` will still scan."""
    fallback_subdir = s.fallback_subdir
    dst_class_dir = s.class_dir(root, row.target_class)
    if dst_class_dir not in uses_subdirs:
        uses_subdirs[dst_class_dir] = class_uses_subdirs(dst_class_dir)
    has_files = dst_class_dir.is_dir() and any(dst_class_dir.iterdir())
    if not has_files:
        return dst_class_dir / row.rel
    # A class read from its top level stops being read there once it gains a subfolder, and a
    # class read from subfolders ignores top-level files, so match the class's existing layout.
    if uses_subdirs[dst_class_dir]:
        return dst_class_dir / (row.rel if len(row.rel.parts) > 1 else Path(fallback_subdir) / row.rel)
    return dst_class_dir / row.rel.name


def resolve_claims(rows: List[Row], fp: Fingerprints) -> None:
    """Turn movers that land on a converted file another source already claims into duplicates/conflicts."""
    claims: Dict[Path, List[Row]] = defaultdict(list)
    for r in rows:
        if r.action in ("stay", "move") and r.converted is not None:
            claims[r.converted].append(r)
    for conv, group in claims.items():
        stayers = [r for r in group if r.action == "stay"]
        movers = sorted((r for r in group if r.action == "move"), key=lambda r: str(r.path))
        if not movers or len(group) == 1:
            continue
        if stayers:
            for m in movers:
                same_as = next((s for s in stayers if fp.same(m.path, s.path)), None)
                if same_as is not None:
                    m.action, m.detail = "duplicate", fp.duplicate_detail(same_as.path)
                    m.keeper = same_as
                else:
                    m.action, m.detail = "conflict", fp.conflict_detail(m.path, stayers[0].path)
            continue
        first = movers[0]
        if all(fp.same(first.path, m.path) for m in movers[1:]):
            for m in movers[1:]:
                m.action, m.detail = "duplicate", fp.duplicate_detail(first.path)
                m.keeper = first
        else:
            for m in movers:
                other = movers[1] if m is first else first
                m.action, m.detail = "conflict", fp.conflict_detail(m.path, other.path)


def resolve_orphan_twins(rows: List[Row], fp: Fingerprints) -> None:
    """
    Mark an orphan that has the same bytes as another source of its class whose converted
    file exists as a duplicate of it. ``mb data deduplicate`` deletes all but one of
    identical files in a CONVERTED folder, and the snapshot keeps one record (one path) for
    identical originals, so such an orphan has neither a converted file nor a snapshot path.
    Only same-size sources are hashed.
    """
    by_size: Dict[Tuple[str, int], List[Row]] = defaultdict(list)
    for r in rows:
        by_size[(r.cls, r.size)].append(r)
    for r in rows:
        if r.action != "orphan" or r.size < 0:
            continue
        twins = [o for o in by_size[(r.cls, r.size)] if o is not r and fp.same(r.path, o.path)]
        kept = (next((o for o in twins if o.action in ("stay", "move")), None)
                or next((o for o in twins if o.converted is not None), None))
        if kept is not None:
            r.action, r.keeper = "duplicate", kept
            r.detail = _("no converted file of its own; identical copy of {other}, which has "
                         "one").format(other=kept.path)
        elif twins:
            note = _("identical copy of {other}, which has no converted file either").format(
                other=twins[0].path)
            r.detail = f"{r.detail}; {note}" if r.detail else note


def plan_root(
    root: Path,
    s: Settings,
    index: Dict[str, Dict[str, Path]],
    snapshot: Optional[SnapshotIndex],
    fp: Fingerprints,
) -> List[Row]:
    suffixes = s.still_suffixes | s.video_suffixes
    rows: List[Row] = []
    for cls in s.classes:
        class_dir = s.class_dir(root, cls)
        if not class_dir.is_dir():
            print(_("  WARNING: {root}: no folder {folder} for class {cls}; "
                    "use --class-map if it has another name there").format(
                root=root, folder=class_dir.name, cls=cls))
            continue
        sizes = {p.relative_to(class_dir): n for p, n in scan_class_sources(class_dir, suffixes).items()}
        rels = list(sizes)
        names = expected_converted_names(s, cls, rels)
        for rel in rels:
            row = Row(root=root, cls=cls, rel=rel, class_dir=class_dir, size=sizes[rel])
            strong, weak, _assigned = names[rel]
            decide(row, match_source(row, strong, weak, index, snapshot, fp), snapshot, fp)
            rows.append(row)
        print(_("  {root} / {folder} ({cls}): {n} source file(s)").format(
            root=root, folder=class_dir.name, cls=cls, n=len(rels)))

    resolve_claims(rows, fp)
    resolve_orphan_twins(rows, fp)

    uses_subdirs: Dict[Path, bool] = {}
    planned: Dict[Path, Row] = {}
    by_path = {Path(os.path.normcase(str(r.path))): r for r in rows}
    for r in rows:
        if r.action == "move":
            dst = destination(root, r, s, uses_subdirs)
            key = Path(os.path.normcase(str(dst)))
            if key in planned:
                r.action = "conflict"
                r.detail = _("destination also planned for {other}").format(other=planned[key].path)
            elif dst.exists():
                if fp.same(dst, r.path):
                    r.action, r.detail = "duplicate", fp.duplicate_detail(dst)
                    r.keeper = by_path.get(key)
                else:
                    r.action, r.detail = "conflict", fp.conflict_detail(r.path, dst)
            else:
                r.dst = dst
                planned[key] = r
        if r.action == "duplicate" or (r.action == "orphan" and s.orphans == "quarantine"):
            r.dst = s.quarantine_root(root) / r.class_dir.name / r.rel
    finalize_duplicates(rows)
    return rows


@dataclass
class SeedStep:
    action: str              # seed_replace | seed_original_present | seed_needs_move | seed_conflict
    row: Row                 # the moving original
    seed_dir: Path
    seed_file: Path          # the matching file found in *seed_dir*
    dst: Optional[Path] = None   # seed_replace: where the original is copied
    detail: str = ""

    def as_csv(self) -> Dict[str, str]:
        r = self.row
        return {"root": str(self.seed_dir), "class": r.cls, "class_dir": r.class_dir.name,
                "rel_path": str(r.rel), "action": self.action, "target_class": r.target_class,
                "converted_name": self.seed_file.name, "dst": str(self.dst) if self.dst else "",
                "seed_file": str(self.seed_file), "detail": self.detail}


def plan_seeds(rows: Sequence[Row], seed_dirs: Dict[str, Path],
               index: Dict[str, Dict[str, Path]], keep_suffixes: frozenset) -> List[SeedStep]:
    """
    Seed folder steps for each planned move, matched by class name and file name only: the
    seed folder of the class it moves into gets the original in place of its converted copy,
    unless the original's suffix is in *keep_suffixes* (JPEG, video) or it has several frames
    (only originals that would be copied are opened to count them); the seed folder of the
    class it leaves is only reported.
    In a folder shared by several classes a seed name is only taken as the mover's when no
    other sharing class has a converted file of that name (*index*).
    """
    listing: Dict[Path, Dict[str, str]] = {}
    sharers: Dict[Path, List[str]] = defaultdict(list)
    for cls, d in seed_dirs.items():
        sharers[d].append(cls)
        if d not in listing:
            with os.scandir(d) as it:
                listing[d] = {e.name.casefold(): e.name for e in it if e.is_file()}
    steps: List[SeedStep] = []
    planned: Dict[Path, SeedStep] = {}
    for r in rows:
        if r.action != "move" or r.dst is None or r.converted is None:
            continue
        conv_key, orig_key = r.converted.name.casefold(), r.rel.name.casefold()

        out_dir, seed_dir = seed_dirs.get(r.cls), seed_dirs.get(r.target_class)
        if out_dir is not None and out_dir != seed_dir:
            out_names = listing[out_dir]
            for key in dict.fromkeys((conv_key, orig_key)):
                if key in out_names:
                    steps.append(SeedStep(
                        "seed_needs_move", r, out_dir, out_dir / out_names[key],
                        detail=_("seed folder of {cls} holds {name}, but its original moves to "
                                 "{target}; move it by hand").format(
                            cls=r.cls, name=out_names[key], target=r.target_class)))

        if seed_dir is None:
            continue
        in_names = listing[seed_dir]
        if conv_key not in in_names or r.path.suffix.lower() in keep_suffixes:
            continue
        seed_file = seed_dir / in_names[conv_key]
        also = [c for c in sharers[seed_dir] if c != r.target_class and c in index.get(conv_key, {})]
        if also:
            steps.append(SeedStep(
                "seed_conflict", r, seed_dir, seed_file,
                detail=_("{name} is also a converted file of {classes}, which share this seed "
                         "folder; left in place").format(name=seed_file.name, classes=", ".join(also))))
            continue
        if orig_key in in_names:
            steps.append(SeedStep(
                "seed_original_present", r, seed_dir, seed_file,
                detail=_("original {name} is already in the seed folder; {seed} left in place").format(
                    name=in_names[orig_key], seed=seed_file.name)))
            continue
        frames = pil_frame_count(windows_long_path(r.path))
        if frames is None:
            steps.append(SeedStep(
                "seed_unreadable", r, seed_dir, seed_file,
                detail=_("could not read {src} to check it is a single frame; {seed} left in "
                         "place").format(src=r.path, seed=seed_file.name)))
            continue
        if frames > 1:
            continue
        dst = seed_dir / r.rel.name
        key = Path(os.path.normcase(str(dst)))
        if key in planned:
            first = planned[key]
            msg = _("{other} would also be copied to {dst}")
            if first.action == "seed_replace":
                first.action, first.dst = "seed_conflict", None
                first.detail = msg.format(other=r.path, dst=dst)
            steps.append(SeedStep("seed_conflict", r, seed_dir, seed_file,
                                  detail=msg.format(other=first.row.path, dst=dst)))
            continue
        planned[key] = SeedStep(
            "seed_replace", r, seed_dir, seed_file, dst=dst,
            detail=_("copy of {src}; {seed} goes to {quarantine}").format(
                src=r.path, seed=seed_file.name, quarantine=Settings.quarantine_root(seed_dir)))
        steps.append(planned[key])
    return steps


def _kept_class(r: Row) -> Optional[str]:
    """
    The class a duplicate's image stays in, following its keeper (through other duplicates)
    to a source that stays or moves; None if that chain ends anywhere else.
    """
    seen: Set[int] = set()
    while r.action == "duplicate":
        if r.keeper is None:
            return r.target_class or None
        if id(r) in seen:
            return None
        seen.add(id(r))
        r = r.keeper
    if r.action == "stay":
        return r.cls
    if r.action == "move" and r.dst is not None:
        return r.target_class
    return None


def finalize_duplicates(rows: List[Row]) -> None:
    """
    Quarantine a duplicate only once its identical copy is certain to remain in the class it
    belongs to: that copy must stay or move there (a mover's own *target_class*; any class for
    an orphan, which has none). Otherwise it stays in place, as ``conflict`` (a mover) or
    ``orphan``. A duplicate whose copy remains in its own class is ``same_class_duplicate``
    and is also left in place.
    """
    kept = {id(r): _kept_class(r) for r in rows if r.action == "duplicate"}
    for r in rows:
        if r.action != "duplicate":
            continue
        end = kept[id(r)]
        other = r.keeper.path if r.keeper is not None else _("the file at its destination")
        if end is None or (r.target_class and end != r.target_class):
            r.action = "conflict" if r.target_class else "orphan"
            r.dst = None
            r.detail = _("identical to {other}, which does not remain in the right class; "
                         "left in place").format(other=other)
        elif end == r.cls:
            r.action, r.dst = "same_class_duplicate", None


def plan_converted_renames(rows: List[Row], s: Settings) -> List[Tuple[Path, Path]]:
    """
    Renames that make the converted file of each moved source (and of sources sharing a class
    with them) carry the name ``mb data convert`` will expect at the source's new location, so
    the next convert run finds and skips it instead of converting it again.
    """
    final: Dict[str, Dict[Path, Path]] = defaultdict(dict)   # class -> rel -> converted file
    affected: Set[str] = set()
    for r in rows:
        if r.action == "move" and r.dst is not None:
            final[r.target_class][r.dst.relative_to(s.converted_root / r.target_class)] = r.converted
            affected.update((r.cls, r.target_class))
        elif r.action == "duplicate" or (r.action == "orphan" and r.dst is not None):
            affected.add(r.cls)
        else:
            final[r.cls][r.rel] = r.converted if r.action == "stay" else None
    renames: List[Tuple[Path, Path]] = []
    for cls in sorted(affected):
        rels = list(final[cls])
        names = expected_converted_names(s, cls, rels)
        for rel, conv in final[cls].items():
            want = names[rel][2]
            if conv is not None and want and conv.name.casefold() != want.casefold():
                renames.append((conv, conv.with_name(want)))
    return renames


# --------------------------------------------------------------------------- applying

class Log:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=LOG_FIELDS)
        self._w.writeheader()
        self.counts: Counter = Counter()

    def write(self, step: str, root: Path, action: str, src: Path, dst: Path, status: str,
              detail: str = "") -> None:
        self._w.writerow({"step": step, "root": str(root), "action": action, "src": str(src),
                          "dst": str(dst), "status": status, "detail": detail})
        self._f.flush()
        self.counts[(action, status)] += 1

    def close(self) -> None:
        self._f.close()


def safe_move(src: Path, dst: Path) -> Tuple[str, str]:
    if not os.path.lexists(windows_long_path(src)):
        return "skipped", _("source missing")
    if os.path.lexists(windows_long_path(dst)):
        return "skipped", _("destination exists")
    try:
        windows_long_path(dst.parent).mkdir(parents=True, exist_ok=True)
        shutil.move(str(windows_long_path(src)), str(windows_long_path(dst)))
    except OSError as e:
        return "error", str(e)
    return "done", ""


def safe_copy(src: Path, dst: Path) -> Tuple[str, str]:
    if not os.path.lexists(windows_long_path(src)):
        return "skipped", _("source missing")
    if os.path.lexists(windows_long_path(dst)):
        return "skipped", _("destination exists")
    try:
        windows_long_path(dst.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(windows_long_path(src)), str(windows_long_path(dst)))
    except OSError as e:
        return "error", str(e)
    return "done", ""


def remove_copy(original: Path, copy: Path) -> Tuple[str, str]:
    """Delete *copy* only while *original* still exists with the same size."""
    try:
        same = os.path.getsize(windows_long_path(original)) == os.path.getsize(windows_long_path(copy))
    except OSError:
        return "skipped", _("copy or original missing")
    if not same:
        return "skipped", _("copy no longer matches the original's size")
    try:
        os.remove(windows_long_path(copy))
    except OSError as e:
        return "error", str(e)
    return "done", ""


def apply_seeds(steps: List[SeedStep], log: Log) -> None:
    """Copy each original in, then quarantine the converted copy it replaces; log the rest as noted."""
    for st in steps:
        if st.action != "seed_replace" or st.dst is None:
            log.write("seed", st.seed_dir, st.action, st.seed_file, st.row.path, "noted", st.detail)
            continue
        status, detail = safe_copy(st.row.path, st.dst)
        log.write("seed", st.seed_dir, "seed_copy", st.row.path, st.dst, status, detail)
        if status == "done":
            q = Settings.quarantine_root(st.seed_dir) / st.seed_file.name
            status, detail = safe_move(st.seed_file, q)
            log.write("seed", st.seed_dir, "seed_quarantine", st.seed_file, q, status, detail)


def apply_renames(renames: List[Tuple[Path, Path]], root: Path, log: Log) -> None:
    """Two passes through temporary names so renames that swap or chain names cannot collide."""
    sources = {Path(os.path.normcase(str(a))) for a, _b in renames}
    staged: List[Tuple[Path, Path, Path]] = []
    for i, (a, b) in enumerate(renames):
        if os.path.lexists(windows_long_path(b)) and Path(os.path.normcase(str(b))) not in sources:
            log.write("rename", root, "rename_converted", a, b, "skipped", _("name taken by another file"))
            continue
        tmp = a.with_name(f"{a.name}{TMP_RENAME_SUFFIX}{i}")
        status, detail = safe_move(a, tmp)
        log.write("rename", root, "rename_converted", a, tmp, status, detail)
        if status == "done":
            staged.append((a, tmp, b))
    for a, tmp, b in staged:
        status, detail = safe_move(tmp, b)
        log.write("rename", root, "rename_converted", tmp, b, status, detail)
        if status != "done":
            # The name is still held (its own rename was skipped); restore the original name.
            status, detail = safe_move(tmp, a)
            log.write("rename", root, "rename_converted", tmp, a, status, detail)


def apply_rows(rows: List[Row], log: Log) -> None:
    for r in rows:
        if r.dst is None or r.action not in ("move", "duplicate", "orphan"):
            continue
        status, detail = safe_move(r.path, r.dst)
        log.write("file", r.root, r.action, r.path, r.dst, status, detail)


# --------------------------------------------------------------------------- commands

def parse_class_maps(
    specs: Sequence[Sequence[str]],
    converted_root: Path,
    classes: Sequence[str],
    known_roots: Sequence[Path],
) -> Dict[Path, Dict[str, str]]:
    """``--class-map ROOT CLASS=FOLDER ...`` values -> {resolved root: {class: folder}}."""
    by_class = {c.casefold(): c for c in classes}
    out: Dict[Path, Dict[str, str]] = {}
    for spec in specs:
        if len(spec) < 2:
            raise ValueError(_("--class-map needs a root and at least one CLASS=FOLDER pair"))
        root = Path(spec[0]).resolve()
        if root == converted_root:
            raise ValueError(_("--class-map cannot rename classes of --converted-root, whose "
                               "folder names define the classes"))
        if root not in known_roots:
            raise ValueError(_("--class-map root {root} is not a --source-root or "
                               "--alt-source-root").format(root=root))
        mapping = out.setdefault(root, {})
        for pair in spec[1:]:
            cls, sep, folder = pair.partition("=")
            cls, folder = cls.strip(), folder.strip()
            if not sep or not cls or not folder:
                raise ValueError(_("--class-map pair {pair!r} is not CLASS=FOLDER").format(pair=pair))
            if cls.casefold() not in by_class:
                raise ValueError(_("--class-map class {cls!r} is not one of: {classes}").format(
                    cls=cls, classes=", ".join(classes)))
            mapping[by_class[cls.casefold()]] = folder
        folders = [f.casefold() for f in mapping.values()]
        if len(set(folders)) != len(folders):
            raise ValueError(_("--class-map for {root} maps two classes to the same folder").format(
                root=root))
    return out


def parse_seed_map(specs: Sequence[Sequence[str]], classes: Sequence[str]) -> Dict[str, Path]:
    """``--seed-map CLASS=FOLDER ...`` values -> {class: resolved seed folder}."""
    by_class = {c.casefold(): c for c in classes}
    out: Dict[str, Path] = {}
    for pair in (p for spec in specs for p in spec):
        cls, sep, folder = pair.partition("=")
        cls, folder = cls.strip(), folder.strip()
        if not sep or not cls or not folder:
            raise ValueError(_("--seed-map pair {pair!r} is not CLASS=FOLDER").format(pair=pair))
        if cls.casefold() not in by_class:
            raise ValueError(_("--seed-map class {cls!r} is not one of: {classes}").format(
                cls=cls, classes=", ".join(classes)))
        cls = by_class[cls.casefold()]
        if cls in out:
            raise ValueError(_("--seed-map lists class {cls} twice").format(cls=cls))
        d = Path(folder).resolve()
        if not d.is_dir():
            raise ValueError(_("folder not found: {path}").format(path=d))
        out[cls] = d
    return out


def cmd_sync(args: argparse.Namespace) -> int:
    converted_root = args.converted_root.resolve()
    roots = [p.resolve() for p in (args.source_root or [converted_root])]
    s = Settings(
        converted_root=converted_root,
        classes=discover_classes(converted_root, args.classes),
        alt_roots=[p.resolve() for p in (args.alt_source_root or [])],
        still_suffixes=_norm_suffixes(args.still_types or DEFAULT_STILL_SUFFIXES),
        video_suffixes=_norm_suffixes(args.video_types or DEFAULT_VIDEO_SUFFIXES),
        fallback_subdir=args.fallback_subdir,
        orphans=args.orphans,
    )
    # Hash names for other roots use the path under the converted root (and alt roots), so
    # those are always tried; adding each other source root covers a raw dir that was linked
    # to it during conversion.
    s.alt_roots += [r for r in roots if r != converted_root and r not in s.alt_roots]
    if not s.classes:
        print(_("ERROR: no class folders with converted files under {root}").format(root=converted_root))
        return 1
    try:
        s.class_dirs = parse_class_maps(args.class_map or [], converted_root, s.classes,
                                        known_roots=[*roots, *s.alt_roots])
        seed_dirs = parse_seed_map(args.seed_map or [], s.classes)
    except ValueError as e:
        print(_("ERROR: {e}").format(e=e))
        return 1
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    print(_("[{mode}] converted root {root}; classes: {classes}").format(
        mode=_("APPLY") if args.apply else _("DRY RUN"), root=converted_root,
        classes=", ".join(s.classes)))
    index = build_converted_index(converted_root, s.classes)
    print(_("Indexed {n} converted file name(s)").format(n=len(index)))
    snapshot = None
    if args.snapshot:
        snapshot = SnapshotIndex.load(args.snapshot)
        print(_("Loaded snapshot {path}: {n_path} path link(s), {n_md5} MD5 record(s)").format(
            path=args.snapshot, n_path=len(snapshot.by_path), n_md5=len(snapshot.by_md5)))
        if args.no_hash:
            print(_("Note: --no-hash: the snapshot is used through path links only"))

    fp = Fingerprints(allow_md5=not args.no_hash)
    all_rows: Dict[Path, List[Row]] = {}
    for root in roots:
        all_rows[root] = plan_root(root, s, index, snapshot, fp)

    renames: List[Tuple[Path, Path]] = []
    if converted_root in all_rows:
        renames = plan_converted_renames(all_rows[converted_root], s)
        matched = {r.converted for r in all_rows[converted_root] if r.converted is not None}
        unmatched = sum(1 for by_cls in index.values() for p in by_cls.values() if p not in matched)
        print(_("Converted files no source in {root} maps to: {n}").format(root=converted_root, n=unmatched))

    # Notes and seed copies name converted files under the converted root, so they are checked
    # against that root's sources (or the first source root when it is not one).
    primary_root = converted_root if converted_root in all_rows else roots[0]
    if args.notes:
        write_notes_audit(index, args.notes, report_dir / f"relabel_notes_audit_{stamp}.csv",
                          plan_rows=all_rows[primary_root])
    seed_keep = _JPEG_SOURCE_SUFFIXES | s.video_suffixes
    seed_steps = plan_seeds(all_rows[primary_root], seed_dirs, index, seed_keep) if seed_dirs else []

    plan_path = report_dir / f"relabel_plan_{stamp}.csv"
    with open(plan_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PLAN_FIELDS)
        w.writeheader()
        for rows in all_rows.values():
            for r in rows:
                if r.action != "stay" or args.include_stays:
                    w.writerow(r.as_csv())
        for a, b in renames:
            w.writerow({"root": str(converted_root), "action": "rename_converted",
                        "converted_name": a.name, "dst": str(b)})
        for st in seed_steps:
            w.writerow(st.as_csv())

    for root, rows in all_rows.items():
        c = Counter(r.action for r in rows)
        unverified = sum(1 for r in rows if r.action == "move" and r.verified != "yes")
        print(_("{root}: {counts}; moves not verified by snapshot: {n}").format(
            root=root, counts=", ".join(f"{k}={v}" for k, v in sorted(c.items())), n=unverified))
    if renames:
        print(_("Converted files whose name the next convert run would not find: {n}").format(n=len(renames)))
        if not args.sync_converted_names:
            print(_("  Pass --sync-converted-names to rename them; otherwise convert re-creates them."))
    if seed_dirs:
        c = Counter(st.action for st in seed_steps)
        print(_("Seed folders: {counts}").format(
            counts=", ".join(f"{k}={v}" for k, v in sorted(c.items())) or "-"))
    print(_("Plan written to {path}").format(path=plan_path))

    if not args.apply:
        print(_("Dry run: nothing changed. Review the plan, then rerun with --apply."))
        return 0
    log = Log(report_dir / f"relabel_applied_{stamp}.csv")
    try:
        # Seeds first: they copy each original from where it is before it moves.
        apply_seeds(seed_steps, log)
        for root, rows in all_rows.items():
            apply_rows(rows, log)
        if renames and args.sync_converted_names:
            apply_renames(renames, converted_root, log)
    finally:
        log.close()
    for (action, status), n in sorted(log.counts.items()):
        print(_("  {action} {status}: {n}").format(action=action, status=status, n=n))
    print(_("Applied log written to {path} (reverse it with the undo command)").format(path=log.path))
    return 0


def cmd_undo(args: argparse.Namespace) -> int:
    with open(args.log, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "done"]
    print(_("[{mode}] reversing {n} completed step(s) from {path}").format(
        mode=_("APPLY") if args.apply else _("DRY RUN"), n=len(rows), path=args.log))
    if not args.apply:
        return 0
    log = Log(args.log.with_name(args.log.stem + "_undo.csv"))
    try:
        for r in reversed(rows):
            if r["action"] == "seed_copy":
                status, detail = remove_copy(Path(r["src"]), Path(r["dst"]))
            else:
                status, detail = safe_move(Path(r["dst"]), Path(r["src"]))
            log.write(r["step"], Path(r["root"]), "undo_" + r["action"], Path(r["dst"]),
                      Path(r["src"]), status, detail)
    finally:
        log.close()
    for (action, status), n in sorted(log.counts.items()):
        print(_("  {action} {status}: {n}").format(action=action, status=status, n=n))
    return 0


# --------------------------------------------------------------------------- audit-notes

# An absolute path (drive letter, UNC or POSIX), optionally marked removed with a leading "XX".
_PATH_RE = re.compile(r"(?P<xx>XX\s+)?(?P<path>(?:[A-Za-z]:[\\/]|\\\\|/)\S.*)$")
_MOVED_TO_RE = re.compile(r"\bto\s+(?P<cls>[^\s/\\]+)[/\\]" + CONVERTED_MEDIA_SUBDIR, re.IGNORECASE)


def _class_and_name(raw: str) -> Optional[Tuple[str, str]]:
    p = PureWindowsPath(raw.strip().replace("\\\\", "\\"))
    parts = [x.casefold() for x in p.parts]
    loc = CONVERTED_MEDIA_SUBDIR.casefold()
    if loc not in parts or parts.index(loc) == 0:
        return None
    return p.parts[parts.index(loc) - 1], p.name


def parse_notes(path: Path) -> List[Dict[str, str]]:
    """
    Expectations from the free-form notes: ``XX <path>`` = removed from that class (and in
    the class a ``moved to <cls>/CONVERTED`` note above it names); a bare path = kept in its
    class; paths between ``MOVED:`` and ``to <cls>/CONVERTED`` = moved to ``<cls>``.
    """
    out: List[Dict[str, str]] = []
    note, note_target, block = "", None, None   # block: list of (lineno, cls, name) in MOVED:
    with open(path, encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                if block is None:
                    note, note_target = "", None
                continue
            if text.upper().startswith("MOVED:"):
                block = []
                continue
            m = _PATH_RE.match(text)
            parsed = _class_and_name(m.group("path")) if m else None
            if parsed:
                cls, name = parsed
                ref = f"{path.name}:{lineno}"
                if block is not None:
                    block.append((ref, cls, name))
                elif m.group("xx"):
                    out.append(dict(ref=ref, name=name, expect="absent", cls=cls, note=note))
                    if note_target:
                        out.append(dict(ref=ref, name=name, expect="present", cls=note_target, note=note))
                else:
                    out.append(dict(ref=ref, name=name, expect="present", cls=cls, note=note))
                continue
            moved = _MOVED_TO_RE.search(text)
            if block is not None and moved:
                for ref, cls, name in block:
                    out.append(dict(ref=ref, name=name, expect="absent", cls=cls, note="MOVED"))
                    out.append(dict(ref=ref, name=name, expect="present", cls=moved.group("cls"), note="MOVED"))
                block = None
                continue
            note = text if not note else f"{note} | {text}"
            note_target = moved.group("cls") if moved else note_target
    if block:
        print(_("WARNING: {path}: MOVED: block without a 'to <class>/CONVERTED' line").format(path=path))
    return out


def parse_action_csv(path: Path) -> List[Dict[str, str]]:
    """Expectations from the last recorded move of each file in a file-action history CSV."""
    last: Dict[str, Dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for lineno, rec in enumerate(csv.DictReader(f), 2):
            src = _class_and_name(rec.get("source") or "")
            if not src:
                continue
            last[src[1].casefold()] = dict(rec, _ref=f"{path.name}:{lineno}")
    out: List[Dict[str, str]] = []
    for rec in last.values():
        src = _class_and_name(rec.get("source") or "")
        dst = _class_and_name(rec.get("destination") or "")
        out.append(dict(ref=rec["_ref"], name=src[1], expect="absent", cls=src[0], note=rec.get("action", "")))
        if dst:
            out.append(dict(ref=rec["_ref"], name=dst[1], expect="present", cls=dst[0], note=rec.get("action", "")))
    return out


def cmd_audit_notes(args: argparse.Namespace) -> int:
    converted_root = args.converted_root.resolve()
    index = build_converted_index(converted_root, discover_classes(converted_root, args.classes))
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    write_notes_audit(index, args.notes, report_dir / f"relabel_notes_audit_{datetime.now():%Y%m%d_%H%M%S}.csv")
    return 0


def _plan_end_class(r: Row) -> Optional[str]:
    """Class a source is in after the plan is applied; None once quarantined."""
    if r.action == "move" and r.dst is not None:
        return r.target_class
    if r.dst is not None:          # duplicate, or orphan with --orphans quarantine
        return None
    return r.cls


def write_notes_audit(
    index: Dict[str, Dict[str, Path]],
    notes: Sequence[Path],
    out_path: Path,
    plan_rows: Optional[Sequence[Row]] = None,
) -> None:
    """
    Check each expectation in *notes* (text notes or action CSVs) against *index*, the
    converted files now. With *plan_rows*, also against the sources whose converted file has
    that name: ``plan`` lists each one's ``action->class`` after the plan (``quarantine`` when
    quarantined), and ``plan_check`` says whether that agrees with the note.
    """
    expectations: List[Dict[str, str]] = []
    for path in notes:
        expectations += parse_action_csv(path) if path.suffix.lower() == ".csv" else parse_notes(path)
    by_converted: Dict[str, List[Row]] = defaultdict(list)
    for r in plan_rows or ():
        if r.converted is not None:
            by_converted[r.converted.name.casefold()].append(r)
    counts: Counter = Counter()
    plan_counts: Counter = Counter()
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["status", "ref", "name", "expect", "class", "now_in",
                                          "plan", "plan_check", "note"])
        w.writeheader()
        for e in expectations:
            key = e["name"].casefold()
            now_in = sorted(index.get(key, {}))
            if not now_in:
                status = "not_found"
            elif (e["cls"] in now_in) == (e["expect"] == "present"):
                status = "ok"
            else:
                status = "MISMATCH"
            counts[status] += 1
            plan, plan_check = "", ""
            if plan_rows is not None:
                sources = by_converted.get(key, [])
                ends = [_plan_end_class(r) for r in sources]
                plan = ";".join(f"{r.action}->{end or 'quarantine'}" for r, end in zip(sources, ends))
                if not sources:
                    plan_check = "no_source"
                elif (e["cls"] in ends) == (e["expect"] == "present"):
                    plan_check = "agrees"
                else:
                    plan_check = "DISAGREES"
                plan_counts[plan_check] += 1
            w.writerow({"status": status, "ref": e["ref"], "name": e["name"], "expect": e["expect"],
                        "class": e["cls"], "now_in": ";".join(now_in), "plan": plan,
                        "plan_check": plan_check, "note": e["note"]})
    print(_("Checked {n} expectation(s): {counts}").format(
        n=len(expectations), counts=", ".join(f"{k}={v}" for k, v in sorted(counts.items()))))
    if plan_rows is not None:
        print(_("Against the plan: {counts}").format(
            counts=", ".join(f"{k}={v}" for k, v in sorted(plan_counts.items()))))
    print(_("Audit written to {path}").format(path=out_path))


# --------------------------------------------------------------------------- CLI

def existing_file(value: str) -> Path:
    p = Path(value)
    if not p.is_file():
        raise argparse.ArgumentTypeError(_("file not found: {path}").format(path=p))
    return p


def existing_dir(value: str) -> Path:
    p = Path(value)
    if not p.is_dir():
        raise argparse.ArgumentTypeError(_("folder not found: {path}").format(path=p))
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=_("Move raw source files into the class their converted JPEG now lives in."))
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--converted-root", type=existing_dir, required=True,
                        help=_("Raw data folder whose <class>/CONVERTED folders hold the correct labels."))
    common.add_argument("--classes", nargs="+", default=None,
                        help=_("Class folder names (default: every folder with converted files)."))
    common.add_argument("--report-dir", type=Path, default=Path("."),
                        help=_("Folder for the plan, log and audit CSVs (default: current folder)."))

    p = sub.add_parser("sync", parents=[common],
                       help=_("Plan, and with --apply perform, the source moves."))
    p.add_argument("--source-root", type=existing_dir, action="append",
                   help=_("A folder with the same <class>/... layout holding source files to move; "
                          "repeatable (default: --converted-root)."))
    p.add_argument("--alt-source-root", type=Path, action="append",
                   help=_("Another path the sources were converted from (e.g. the target of a "
                          "linked raw data folder); repeatable."))
    p.add_argument("--class-map", nargs="+", action="append", metavar="ROOT_OR_CLASS=FOLDER",
                   help=_("ROOT CLASS=FOLDER [CLASS=FOLDER ...]: in the --source-root or "
                          "--alt-source-root ROOT, class CLASS (named as under --converted-root) "
                          "is the folder FOLDER; unlisted classes keep their name. Repeatable, "
                          "once per root."))
    p.add_argument("--seed-map", nargs="+", action="append", metavar="CLASS=FOLDER",
                   help=_("CLASS=FOLDER [CLASS=FOLDER ...]: the flat generation seed folder for "
                          "CLASS, holding copies of converted files; the class an original moves "
                          "into gets it in place of its converted copy (single-frame "
                          "originals other than JPEG only), the class it leaves is only reported. Classes may share a folder. "
                          "Repeatable."))
    p.add_argument("--snapshot", type=existing_file, default=None,
                   help=_("Unified snapshot JSON (snapshot_<run_id>.json) for matching and verifying "
                          "sources by recorded path (and by MD5 unless --no-hash)."))
    p.add_argument("--no-hash", action="store_true",
                   help=_("Use --snapshot through its path links only, without hashing sources "
                          "for MD5 lookup or verification. Sources that share a converted file "
                          "or destination are still compared by MD5."))
    p.add_argument("--still-types", nargs="+", default=None,
                   help=_("Still-image extensions (default: the default pipeline's data.image_types)."))
    p.add_argument("--video-types", nargs="+", default=None,
                   help=_("Video extensions (default: the default pipeline's data.video_types)."))
    p.add_argument("--fallback-subdir", default="relabelled",
                   help=_("Subfolder for a top-level source moved into a class read from subfolders."))
    p.add_argument("--orphans", choices=("leave", "quarantine"), default="leave",
                   help=_("What to do with sources that have no converted file (default: leave)."))
    p.add_argument("--sync-converted-names", action="store_true",
                   help=_("Rename converted files to the names convert expects after the moves."))
    p.add_argument("--notes", type=existing_file, nargs="+", default=None,
                   help=_("Also write the audit-notes report for these notes files / action CSVs, "
                          "with each note checked against what the plan does to its sources "
                          "(plan, plan_check columns)."))
    p.add_argument("--include-stays", action="store_true",
                   help=_("Also list sources that stay where they are in the plan CSV."))
    p.add_argument("--apply", action="store_true",
                   help=_("Make the changes; without it, only write the plan."))
    p.set_defaults(func=cmd_sync)

    u = sub.add_parser("undo", help=_("Reverse an applied log."))
    u.add_argument("log", type=existing_file, help=_("relabel_applied_<time>.csv to reverse."))
    u.add_argument("--apply", action="store_true",
                   help=_("Make the changes; without it, only count them."))
    u.set_defaults(func=cmd_undo)

    a = sub.add_parser("audit-notes", parents=[common],
                       help=_("Compare hand-kept notes / action CSVs with the converted folders."))
    a.add_argument("notes", type=existing_file, nargs="+",
                   help=_("Notes files (free-form text) and file-action history CSVs."))
    a.set_defaults(func=cmd_audit_notes)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
