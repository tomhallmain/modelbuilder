#!/usr/bin/env python3
"""
Move the seed files that ``relabel_sources_from_converted.py sync`` reported as
``seed_needs_move`` into the seed folder of the class their original moved to, together with
the files generated from them.

Each ``seed_needs_move`` row of that run's plan CSV (``relabel_plan_<time>.csv``) names the seed
folder (``root``), the seed file (``converted_name``) and the class its original moved to
(``target_class``); ``--seed-map`` gives that class's seed folder. Files generated from a seed
are in the same folder, named ``<seed stem>_<1-8 letters>.<ext>`` (one or more underscores;
``<seed name with extension>_...`` also matches). They should be PNGs: any other extension is
moved with a warning. A file whose destination already holds identical bytes (by MD5) replaces
it, keeping the moved file's own timestamps; a destination with different bytes, or one planned
for another file, leaves it in place, as does matching several seeds.

Prints every seed with the generated files found for it and what happens to each; that output is
the only record. Dry run by default; ``--apply`` moves the files.

Usage:
    python scripts/relabel_sources_supplement_move_stale_seed_files.py relabel_plan_<time>.csv \\
        --converted-root raw_data --seed-map <class>=<folder> [<class>=<folder> ...] [--apply]
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from mb.utils.translations import _
from mb.utils.utils import windows_long_path
from relabel_sources_from_converted import (
    Fingerprints,
    discover_classes,
    existing_dir,
    existing_file,
    parse_seed_map,
    safe_move,
)

REQUIRED_COLUMNS = ("action", "root", "class", "target_class", "converted_name")
GENERATED_SUFFIX = ".png"


@dataclass
class Step:
    kind: str                # seed | generated
    seed: str                # seed file name the step belongs to
    cls: str                 # class whose seed folder the file is in
    target_class: str
    src: Path
    dst: Optional[Path] = None   # None: left in place, for the reason in *detail*
    detail: str = ""
    overwrite: bool = False  # *dst* holds identical bytes and is replaced

    @property
    def group(self) -> Tuple[str, str]:
        return _key(self.src.parent), self.seed.casefold()


def _key(path: Path) -> str:
    return os.path.normcase(str(path))


def generated_pattern(seed_name: str) -> "re.Pattern[str]":
    """``<stem>_+[a-z]{1,8}.<ext>`` (or with the full seed name in place of the stem)."""
    prefixes = "|".join(re.escape(p) for p in dict.fromkeys((Path(seed_name).stem, seed_name)))
    return re.compile(rf"(?:{prefixes})_+[a-z]{{1,8}}\.[^.]+", re.IGNORECASE)


def read_needs_move(plan_csv: Path) -> List[Dict[str, str]]:
    with open(plan_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(_("{path} is not a relabel plan CSV (missing columns: {cols})").format(
                path=plan_csv, cols=", ".join(missing)))
        return [r for r in reader if r["action"] == "seed_needs_move"]


def plan(rows: Sequence[Dict[str, str]], seed_dirs: Dict[str, Path]) -> List[Step]:
    """Seed steps in row order, then generated steps."""
    by_class = {c.casefold(): d for c, d in seed_dirs.items()}
    seed_names: Dict[str, Set[str]] = defaultdict(set)     # folder key -> seed names (casefolded)
    for r in rows:
        seed_names[_key(Path(r["root"]))].add(r["converted_name"].casefold())

    listing: Dict[str, List[str]] = {}
    steps: List[Step] = []
    claims: Dict[str, List[Step]] = defaultdict(list)       # generated file key -> claiming steps
    seen: Set[str] = set()
    for r in rows:
        src_dir, name = Path(r["root"]), r["converted_name"]
        cls, target = r["class"], r["target_class"]
        src = src_dir / name
        if _key(src) in seen:
            continue
        seen.add(_key(src))
        dst_dir = by_class.get(target.casefold())
        if dst_dir is None:
            steps.append(Step("seed", name, cls, target, src,
                              detail=_("class {target} has no --seed-map folder").format(target=target)))
            continue
        if _key(dst_dir) == _key(src_dir):
            steps.append(Step("seed", name, cls, target, src,
                              detail=_("already in the seed folder of {target}").format(target=target)))
            continue
        steps.append(Step("seed", name, cls, target, src, dst_dir / name))

        if _key(src_dir) not in listing:
            try:
                with os.scandir(windows_long_path(src_dir)) as it:
                    listing[_key(src_dir)] = sorted(e.name for e in it if e.is_file())
            except OSError:
                listing[_key(src_dir)] = []
        pattern = generated_pattern(name)
        for g in listing[_key(src_dir)]:
            if g.casefold() in seed_names[_key(src_dir)] or not pattern.fullmatch(g):
                continue
            claims[_key(src_dir / g)].append(
                Step("generated", name, cls, target, src_dir / g, dst_dir / g))

    for group in claims.values():
        st = group[0]
        if len(group) > 1:
            st.dst = None
            st.detail = _("matches the generated-file names of several seeds: {seeds}").format(
                seeds=", ".join(g.seed for g in group))
        steps.append(st)

    # Leave alone anything whose destination is taken now or planned for an earlier file, and
    # the generated files of a seed left in place (seed steps come first in *steps*). A seed
    # already moved by hand (source gone) does not hold its generated files back.
    fp = Fingerprints(allow_md5=True)
    planned: Dict[str, Step] = {}
    held: Set[Tuple[str, str]] = set()
    for st in steps:
        if st.dst is None:
            if st.kind == "seed":
                held.add(st.group)
            continue
        if st.kind == "generated" and st.group in held:
            st.dst, st.detail = None, _("its seed is not moved")
            continue
        if not os.path.lexists(windows_long_path(st.src)):
            st.dst, st.detail = None, _("source missing (moved already?)")
        elif _key(st.dst) in planned:
            st.dst, st.detail = None, _("destination also planned for {other}").format(
                other=planned[_key(st.dst)].src)
        elif os.path.lexists(windows_long_path(st.dst)):
            if fp.same(st.src, st.dst):
                st.overwrite = True
            else:
                st.dst, st.detail = None, _("destination exists with different content: {dst}").format(
                    dst=st.dst)
        if st.dst is not None:
            planned[_key(st.dst)] = st
        if st.kind == "seed" and st.dst is None and os.path.lexists(windows_long_path(st.src)):
            held.add(st.group)
    return steps


def overwrite_move(src: Path, dst: Path) -> Tuple[str, str]:
    """
    Replace *dst* with *src*. A rename on the same drive keeps every timestamp; across drives
    the copy keeps the modified time but gets a new creation time.
    """
    s, d = windows_long_path(src), windows_long_path(dst)
    try:
        os.replace(s, d)
    except OSError:
        try:
            shutil.copy2(s, d)
            os.remove(s)
        except OSError as e:
            return "error", str(e)
    return "done", ""


def report(st: Step, indent: str, apply: bool) -> str:
    """Print one file's line (moving it first with *apply*); return its outcome."""
    planned = "overwrite" if st.overwrite else "move"
    if st.dst is None:
        outcome = "left"
        status = _("left in place: {why}").format(why=st.detail)
    elif not apply:
        outcome = planned
        status = _("to overwrite identical file") if st.overwrite else _("to move")
    else:
        result, detail = (overwrite_move if st.overwrite else safe_move)(st.src, st.dst)
        outcome = planned if result == "done" else "failed"
        if result != "done":
            status = f"{result}: {detail}"
        else:
            status = _("overwrote identical file") if st.overwrite else _("moved")
    label = _("seed") if st.kind == "seed" else _("generated")
    arrow = f" -> {st.dst}" if st.dst else ""
    print(f"{indent}{label}: {st.src}{arrow}  [{status}]")
    if st.kind == "generated" and st.src.suffix.lower() != GENERATED_SUFFIX:
        print(f"{indent}  " + _("WARNING: generated file is not a PNG"))
    return outcome


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=_(
        "Move seed files reported as seed_needs_move, and the files generated from them, into "
        "the seed folder of the class their original moved to."))
    parser.add_argument("plan_csv", type=existing_file,
                        help=_("relabel_plan_<time>.csv from the relabel sync run."))
    parser.add_argument("--converted-root", type=existing_dir, required=True,
                        help=_("Raw data folder whose class folders name the classes (as for the relabel sync)."))
    parser.add_argument("--seed-map", nargs="+", action="append", required=True, metavar="CLASS=FOLDER",
                        help=_("CLASS=FOLDER [CLASS=FOLDER ...]: each class's seed folder, as for the "
                               "relabel sync. Repeatable."))
    parser.add_argument("--apply", action="store_true",
                        help=_("Move the files; without it, only report what would move."))
    args = parser.parse_args(argv)

    try:
        classes = discover_classes(args.converted_root.resolve(), None)
        seed_dirs = parse_seed_map(args.seed_map, classes)
        rows = read_needs_move(args.plan_csv)
    except ValueError as e:
        print(_("ERROR: {e}").format(e=e))
        return 1

    print(_("[{mode}] {n} seed_needs_move row(s) in {path}").format(
        mode=_("APPLY") if args.apply else _("DRY RUN"), n=len(rows), path=args.plan_csv))
    steps = plan(rows, seed_dirs)
    generated: Dict[Tuple[str, str], List[Step]] = defaultdict(list)
    for st in steps:
        if st.kind == "generated":
            generated[st.group].append(st)

    counts: Counter = Counter()
    for st in (s for s in steps if s.kind == "seed"):
        print()
        print(_("{cls} -> {target}").format(cls=st.cls, target=st.target_class))
        counts[("seed", report(st, "  ", args.apply))] += 1
        gens = generated.get(st.group, [])
        if not gens and st.dst is not None:
            print("    " + _("no generated files found"))
        for g in gens:
            counts[("generated", report(g, "    ", args.apply))] += 1
            if g.src.suffix.lower() != GENERATED_SUFFIX:
                counts[("generated", "not_png")] += 1

    print()
    print(_("Seeds: {counts}").format(
        counts=", ".join(f"{k}={v}" for (kind, k), v in sorted(counts.items()) if kind == "seed") or "-"))
    print(_("Generated files: {counts}").format(
        counts=", ".join(f"{k}={v}" for (kind, k), v in sorted(counts.items()) if kind == "generated") or "-"))
    if not args.apply:
        print(_("Dry run: nothing changed. Rerun with --apply to move the files marked 'to move' "
                "or 'to overwrite'."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
