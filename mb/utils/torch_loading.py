"""Loading PyTorch files without running code stored in them.

A ``.pth``/``.pt`` file is a pickle, and unpickling can execute arbitrary code. Every
``torch.load`` in ``mb`` goes through :func:`load_torch_file`, which admits only tensors
and plain containers unless the caller is inside :func:`unsafe_torch_loading`.
"""

from __future__ import annotations

import pickle
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator

from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)

ALLOW_UNSAFE_LOAD_FLAG = "--allow-unsafe-load"

# Per context, so a CLI run that opts in does not affect loads on other threads.
_unsafe_allowed: ContextVar[bool] = ContextVar("mb_unsafe_torch_loading", default=False)


class UnsafeTorchFileError(ValueError):
    """The file holds something other than tensors and plain containers, or is damaged."""


@contextmanager
def unsafe_torch_loading(allowed: bool = True) -> Iterator[None]:
    """Let :func:`load_torch_file` unpickle arbitrary objects within this block."""
    token = _unsafe_allowed.set(bool(allowed))
    try:
        yield
    finally:
        _unsafe_allowed.reset(token)


def _reason(err: Exception) -> str:
    """The line naming the rejected object; torch surrounds it with advice on its own API."""
    lines = [line.strip() for line in str(err).splitlines() if line.strip()]
    for line in lines:
        if "WeightsUnpickler error" in line:
            return line
    return lines[0] if lines else type(err).__name__


def load_torch_file(path: Path, map_location: Any = "cpu") -> Any:
    """
    ``torch.load`` restricted to weights.

    Raises:
        UnsafeTorchFileError: The file cannot be read under that restriction.
    """
    import torch

    if _unsafe_allowed.get():
        logger.warning(
            _("Loading {path} without the weights-only restriction; code in the file can run.").format(
                path=path
            )
        )
        return torch.load(path, map_location=map_location, weights_only=False)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as e:
        raise UnsafeTorchFileError(
            _(
                "{path} was not loaded: it is damaged or contains more than weights, and "
                "loading such a file can run code stored in it. If you trust its origin, "
                "run the mb command with {flag}. Details: {err}"
            ).format(path=path, flag=ALLOW_UNSAFE_LOAD_FLAG, err=_reason(e))
        ) from e
