"""Shared pytest configuration and fixtures.

Pytest does not silence the stdlib ``logging`` package: handlers that write to
stderr still print during the run unless levels are raised. Chatty ``INFO`` from
application/pipeline config reload is quieted in :func:`mb.utils.logging_setup.get_logger`
when ``MODELBUILDER_TEST_APP_DATA`` is set (see also ``tests/ui/conftest.py`` bootstrap order).
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

# Ephemeral app-data root: application.yaml, pipeline.yaml, logs and the app info
# cache never use the developer's app data folder during pytest (see
# :func:`mb.utils.logging_setup.get_app_data_dir`), and repo-root cache files are
# not moved while it is set. tests/ui/conftest.py may set this first (it loads
# before this file); only create one temp dir.
if not os.environ.get("MODELBUILDER_TEST_APP_DATA"):
    _test_app_data = tempfile.mkdtemp(prefix="modelbuilder_test_appdata_")
    os.environ["MODELBUILDER_TEST_APP_DATA"] = _test_app_data

    def _remove_test_app_data() -> None:
        from mb.utils.logging_setup import close_log_file_handlers

        close_log_file_handlers()
        shutil.rmtree(_test_app_data, ignore_errors=True)

    atexit.register(_remove_test_app_data)

# Isolate :mod:`utils.app_info_cache` from encrypted store / user cache (see ``IsolationAppInfoCache``).
# Set when unset or empty: an empty value counts as off and would load the real
# cache with the real key material. An explicit ``0`` still opts out.
if not os.environ.get("MODELBUILDER_TEST_CACHE", "").strip():
    os.environ["MODELBUILDER_TEST_CACHE"] = "1"
# The encryptor backs up its key store off-drive after every write, and with no
# destination set it picks the first writable external drive -- the developer's
# real one. Pinned into the session dir. MODELBUILDER_KEY_STORE_DIR is left
# unset: nothing here replaces the real keychain, and a key store in a scratch
# dir reached with it would migrate the real keychain items into the scratch
# dir and delete them. Tests that need a key store set both, with a fake
# keyring (tests/unit/test_encryptor.py).
os.environ["MODELBUILDER_KEY_BACKUP_DIR"] = os.path.join(
    os.environ["MODELBUILDER_TEST_APP_DATA"], "key_backup"
)
# Relative dataset/model/run paths with no user YAML resolve under the work dir
# (default <Documents>/ModelBuilder), so a test that trains on defaults writes there.
os.environ["MODELBUILDER_WORK_DIR"] = os.path.join(
    os.environ["MODELBUILDER_TEST_APP_DATA"], "work"
)
# mb.utils.sleep_prevention keeps one machine-wide state file shared with other
# apps; CLI and GUI task tests acquire wake locks, which must not touch it.
os.environ["SLEEP_PREVENTION_STATE_DIR"] = os.path.join(
    os.environ["MODELBUILDER_TEST_APP_DATA"], "sleep_prevention"
)

from pathlib import Path
from typing import List

import pytest

from PIL import Image

from mb.utils.logging_setup import _test_quiet_logger_full_names

from tests.fixtures.synthetic_dataset import build_synthetic_raw_data_dir


def _quiet_modelbuilder_loggers() -> None:
    import logging

    if not os.environ.get("MODELBUILDER_TEST_APP_DATA"):
        return
    for name in _test_quiet_logger_full_names():
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        for h in lg.handlers:
            h.setLevel(logging.WARNING)


@pytest.fixture(autouse=True)
def _reset_pipeline_workspace_root():
    """A MainWindow built by a UI test records the GUI workspace root module-wide; later
    tests must not resolve config paths against it."""
    yield
    from mb.pipeline_config import set_workspace_root

    set_workspace_root(None)


def pytest_configure(config: pytest.Config) -> None:
    """
    Runs after this conftest's imports (including pipeline/config loggers). Ensures
    routine INFO does not flood stderr — import order can still create loggers before
    ``MODELBUILDER_TEST_APP_DATA`` is visible to a submodule.
    """
    _quiet_modelbuilder_loggers()


def pytest_sessionstart(session: pytest.Session) -> None:
    """Re-apply after any plugin may have adjusted logging; before tests execute."""
    _quiet_modelbuilder_loggers()


def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    """
    Stabilize order (pytest discovery order is not guaranteed):

    1. ``test_synthetic_dataset_factory`` — smoke-test the shared builder first
    2. ``tests/integration/`` — data pipeline steps
    3. ``tests/framework/`` — optional framework smoke (torch/tf)
    4. Other unit tests (e.g. CLI, cancellation, run args)
    5. ``tests/ui/`` — headless PySide6 (pytest-qt); ``test_ui_e2e_headless`` runs **last**
       within this folder so Train → Convert → Info widget flow runs after page unit tests
    6. ``tests/e2e/`` — full CLI pipeline last
    """

    def _phase(nodeid: str) -> int:
        n = nodeid.replace("\\", "/")
        if "test_synthetic_dataset_factory" in n:
            return 0
        if "/integration/" in n:
            return 1
        if "/framework/" in n:
            return 2
        if "/ui/" in n:
            return 5
        if "/e2e/" in n:
            return 6
        return 3

    def _ui_e2e_last(nodeid: str) -> int:
        """Within ``tests/ui/``, run ``test_ui_e2e_headless.py`` after all other UI modules."""
        n = nodeid.replace("\\", "/")
        if "/ui/" in n and "test_ui_e2e_headless.py" in n:
            return 1
        return 0

    items[:] = sorted(
        items,
        key=lambda it: (_phase(it.nodeid), _ui_e2e_last(it.nodeid), it.nodeid),
    )


@pytest.fixture
def synthetic_raw_data_dir(tmp_path: Path) -> Path:
    """
    A temporary raw data directory with ~100 synthetic JPEGs under
    ``<class>/CONVERTED/``, matching :class:`mb.data.dataset.DatasetCreator`.
    """
    root = tmp_path / "raw_data"
    build_synthetic_raw_data_dir(root, total_images=100, seed=42)
    return root


@pytest.fixture
def synthetic_raw_data_dir_custom_total(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """
    Same as ``synthetic_raw_data_dir`` but total image count comes from
    ``request.param`` (default 100). Use::

        @pytest.mark.parametrize("synthetic_raw_data_dir_custom_total", [24], indirect=True)
    """
    total = getattr(request, "param", 100)
    root = tmp_path / "raw_data"
    build_synthetic_raw_data_dir(root, total_images=int(total), seed=42)
    return root


@pytest.fixture
def two_class_classification_data_dir(tmp_path: Path) -> Path:
    """
    Minimal ImageFolder layout (two classes) for :class:`~mb.training.trainer.ModelTrainer` smoke tests.
    """
    data = tmp_path / "data"
    for split, per_class in (("train", 4), ("test", 2)):
        for ci, cls in enumerate(("class_a", "class_b")):
            d = data / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                path = d / f"img_{i:02d}.jpg"
                Image.new(
                    "RGB",
                    (64, 64),
                    (10 + i * 8, 30 + ci * 15, 90),
                ).save(path, quality=92)
    return data


@pytest.fixture
def multi_label_classification_data_dir(two_class_classification_data_dir: Path) -> Path:
    """
    The two-class layout plus a label schema and manifest, for multi-label runs.

    Deliberately declares a third label, ``extra``, that has no folder of its own and
    appears only through the manifest. That is the case a folder count cannot see, so any
    code sizing the output layer from directories rather than the schema fails here.
    """
    import json

    data = two_class_classification_data_dir
    (data / "label_schema.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "labels": ["class_a", "class_b", "extra"],
                "axes": {"grouped": {"ordered": False, "labels": ["class_a", "extra"]}},
                "default_thresholds": {"extra": 0.4},
                "default_threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )
    # A few images carry a second label; both splits get some so `extra` has support when
    # scored, not just when trained.
    records = [
        {"path": "train/class_a/img_00.jpg", "labels": ["extra"]},
        {"path": "train/class_a/img_01.jpg", "labels": ["extra"]},
        {"path": "train/class_b/img_00.jpg", "labels": ["extra"]},
        {"path": "test/class_a/img_00.jpg", "labels": ["extra"]},
    ]
    (data / "labels.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    return data
