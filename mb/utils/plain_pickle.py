"""Reading pickle files that hold only plain data.

Unpickling can execute arbitrary code, and it does so through the classes and functions a
pickle names. Refusing every such name leaves strings, numbers, bytes and the built-in
containers, which need none.
"""

from __future__ import annotations

import pickle
from typing import Any, BinaryIO

from mb.utils.translations import _


class _PlainUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(
            _("the file contains more than plain data ({name})").format(name=f"{module}.{name}")
        )


def load_plain_pickle(file: BinaryIO) -> Any:
    """
    ``pickle.load`` restricted to plain data.

    Raises:
        pickle.UnpicklingError: The file is damaged or names a class or function.
    """
    return _PlainUnpickler(file).load()
