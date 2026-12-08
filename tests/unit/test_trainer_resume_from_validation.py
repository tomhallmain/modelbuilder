"""ModelTrainer.train rejects a --resume-from path that is not an existing file.

A wrong path must fail before any setup, not start a fresh run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")

import mb.training.trainer as trainer_module
from mb.models.types import ArchitectureType, FrameworkType
from mb.training.run_args import TrainingRunArgs
from mb.training.trainer import ModelTrainer
from mb.utils.translations import _


class _HandlerReached(Exception):
    """Raised by the stub handler lookup: validation passed and setup began."""


def _run_args(tmp_path: Path, resume_from: Path | None) -> TrainingRunArgs:
    return TrainingRunArgs(
        framework=FrameworkType.PYTORCH,
        architecture=ArchitectureType.RESNET34,
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "models",
        resume_from=resume_from,
        run_id=None,
        update_snapshot=False,
        cli_hyperparams={},
    )


@pytest.fixture
def stub_handler_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop train() at its first setup step, after resume validation."""

    def _stop(*_args, **_kwargs):
        raise _HandlerReached()

    monkeypatch.setattr(trainer_module, "get_classification_handler", _stop)


def _expected_message(path: Path) -> str:
    return _("Checkpoint to resume from not found: {path}").format(path=path)


def test_missing_resume_file_raises_before_setup(tmp_path: Path, stub_handler_lookup) -> None:
    missing = tmp_path / "models" / "checkpoint_epoch_7.pth"
    trainer = ModelTrainer(FrameworkType.PYTORCH)

    with pytest.raises(FileNotFoundError) as exc_info:
        trainer.train(_run_args(tmp_path, missing))

    assert str(exc_info.value) == _expected_message(missing)


def test_directory_as_resume_path_raises(tmp_path: Path, stub_handler_lookup) -> None:
    trainer = ModelTrainer(FrameworkType.PYTORCH)

    with pytest.raises(FileNotFoundError) as exc_info:
        trainer.train(_run_args(tmp_path, tmp_path))

    assert str(exc_info.value) == _expected_message(tmp_path)


def test_existing_resume_file_passes_validation(tmp_path: Path, stub_handler_lookup) -> None:
    checkpoint = tmp_path / "checkpoint_epoch_3.pth"
    checkpoint.write_bytes(b"")
    trainer = ModelTrainer(FrameworkType.PYTORCH)

    with pytest.raises(_HandlerReached):
        trainer.train(_run_args(tmp_path, checkpoint))


def test_no_resume_path_passes_validation(tmp_path: Path, stub_handler_lookup) -> None:
    trainer = ModelTrainer(FrameworkType.PYTORCH)

    with pytest.raises(_HandlerReached):
        trainer.train(_run_args(tmp_path, None))
