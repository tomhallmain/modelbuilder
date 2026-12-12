"""Damaged image files for tests of image loading and validation."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image


def write_truncated_jpeg(path: Path, cut: int = 500) -> None:
    """A noisy 64x64 JPEG with its last *cut* bytes removed; Pillow reports it truncated."""
    rng = random.Random(0)
    img = Image.frombytes("RGB", (64, 64), bytes(rng.randrange(256) for _ in range(64 * 64 * 3)))
    img.save(path, format="JPEG", quality=95)
    data = path.read_bytes()
    path.write_bytes(data[:-cut])
