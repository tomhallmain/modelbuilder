"""Limits the paths a tool accepts to the folders the server was started with."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import List, Sequence


class PathNotAllowed(ValueError):
    """A path argument is unusable; the message is meant for the client."""


def _normalized(path: str) -> Path:
    """*path* without ``..`` and the like, determined without touching the file system."""
    return Path(os.path.normpath(path))


def is_occupied(path: Path) -> bool:
    """Whether writing to *path* would touch existing data: a file, or a folder with contents."""
    try:
        return any(path.iterdir()) if path.is_dir() else os.path.lexists(path)
    except OSError:
        return True


class PathPolicy:
    """
    The allowed root folders. Messages are English: they are part of the tool interface,
    which must not depend on the locale.
    """

    def __init__(self, roots: Sequence[Path]) -> None:
        self.roots: List[Path] = [Path(r).resolve() for r in roots]
        # A path may be spelled the way its root was given, e.g. through a mapped drive.
        self._spellings = [*self.roots, *(_normalized(os.path.abspath(r)) for r in roots)]

    def contains(self, path: Path) -> bool:
        """Whether an already resolved *path* lies in a root."""
        return any(path == r or path.is_relative_to(r) for r in self.roots)

    def _lexical(self, raw: str) -> Path:
        # Checked before the path is resolved: resolving a network path would contact its host.
        if "\0" in raw or not os.path.isabs(raw):
            raise PathNotAllowed(f"Not an absolute path: {raw!r}")
        path = _normalized(raw)
        if not any(path == r or path.is_relative_to(r) for r in self._spellings):
            raise PathNotAllowed(f"Path is outside the allowed folders: {raw}")
        return path

    def resolve(self, raw: str) -> Path:
        """*raw* as a resolved path inside a root, following symlinks. It need not exist."""
        try:
            path = self._lexical(raw).resolve()
        except (OSError, RuntimeError) as e:
            raise PathNotAllowed(f"Cannot resolve path {raw}: {e}") from e
        if not self.contains(path):
            raise PathNotAllowed(f"Path is outside the allowed folders: {raw}")
        return path

    def file(self, raw: str, suffixes: Sequence[str] = ()) -> Path:
        """An existing file, with one of *suffixes* if given."""
        path = self.resolve(raw)
        if suffixes and path.suffix.lower() not in suffixes:
            raise PathNotAllowed(f"Unsupported file type (need {', '.join(suffixes)}): {raw}")
        if not path.is_file():
            raise PathNotAllowed(f"File not found: {raw}")
        return path

    def outputs(self, paths: Sequence[Path], *, overwrite: bool) -> List[Path]:
        """*paths* a command writes to, resolved. Existing data is refused unless *overwrite*."""
        resolved = [self.resolve(str(p)) for p in paths]
        for path in resolved:
            if not overwrite and is_occupied(path):
                raise PathNotAllowed(f"Already exists: {path}. Set overwrite to replace it.")
        return resolved

    def output_directory(self, raw: str, *, overwrite: bool) -> Path:
        """
        A folder a command fills with files of its own naming. It need not exist. With
        *overwrite* it may hold data, but no links that lead outside.
        """
        [folder] = self.outputs([self.resolve(raw)], overwrite=overwrite)
        if folder.is_dir():
            for entry in folder.iterdir():
                self.resolve(str(entry))
        return folder

    def output_file(self, raw: str, suffix: str) -> Path:
        """A file to be written, whose name ends in *suffix*. It need not exist."""
        path = self.resolve(raw)
        if path.suffix.lower() != suffix:
            raise PathNotAllowed(f"The output file must end in {suffix}: {raw}")
        return path

    def directory(self, raw: str) -> Path:
        """An existing folder."""
        path = self.resolve(raw)
        if not path.is_dir():
            raise PathNotAllowed(f"Folder not found: {raw}")
        return path

    def directories(self, raw: str) -> List[Path]:
        """An existing folder, or all folders matching *raw* when it holds wildcards."""
        if not glob.has_magic(raw):
            return [self.directory(raw)]
        matches = sorted(glob.glob(str(self._lexical(raw))))
        return [self.resolve(m) for m in matches if os.path.isdir(m)]
