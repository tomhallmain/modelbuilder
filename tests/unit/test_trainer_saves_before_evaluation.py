"""ModelTrainer.train keeps the finished model when a step after training fails.

Also covers the worker count of the loaders, since running out of memory in loader workers
is one way for the evaluation to fail.
"""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import mb.training.trainer as trainer_module
from mb.cancellation import OperationCancelled
from mb.models.frameworks.pytorch.data_loader import create_data_loaders
from mb.models.types import ArchitectureType, FrameworkType
from mb.training.run_args import TrainingRunArgs
from mb.training.trainer import ModelTrainer
from mb.utils.command_output import ErrorCode, capture_command_output, record_error
from mb.utils.translations import _


class _Loader:
    """Stands in for a data loader; a plain class so that it can be weakly referenced."""


class _FakeHandler:
    def validate_data(self, _data_dir: Path) -> bool:
        return True

    def get_num_classes(self, _data_dir: Path) -> int:
        return 2

    def get_default_hyperparams(self) -> Dict[str, Any]:
        return {"frozen_epochs": 1, "unfrozen_epochs": 0, "frozen_lr": 0.001}


class _FakeFrameworkTrainer:
    """Trains nothing; ``evaluate`` calls *on_evaluate*."""

    def __init__(self, on_evaluate: Callable[[], Dict[str, float]]) -> None:
        self._on_evaluate = on_evaluate
        self.train_loader_ref: Any = None

    def create_model(self, **_kwargs: Any) -> object:
        return object()

    def create_data_loaders(self, **_kwargs: Any) -> tuple:
        train_loader = _Loader()
        self.train_loader_ref = weakref.ref(train_loader)
        return train_loader, _Loader()

    def train(self, *, model: object, **_kwargs: Any) -> object:
        return model

    def save_model(self, _model: object, path: Path, format: str = "native") -> Path:
        path.write_bytes(b"weights")
        return path

    def evaluate(self, _model: object, _val_loader: object, **_kwargs: Any) -> Dict[str, float]:
        return self._on_evaluate()


def _trainer(
    monkeypatch: pytest.MonkeyPatch, on_evaluate: Callable[[], Dict[str, float]]
) -> ModelTrainer:
    monkeypatch.setattr(
        trainer_module, "get_classification_handler", lambda *_a, **_k: _FakeHandler()
    )
    trainer = ModelTrainer(FrameworkType.PYTORCH)
    trainer.framework_trainer = _FakeFrameworkTrainer(on_evaluate)
    return trainer


def _run_args(tmp_path: Path) -> TrainingRunArgs:
    return TrainingRunArgs(
        framework=FrameworkType.PYTORCH,
        architecture=ArchitectureType.RESNET18,
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "models",
        resume_from=None,
        run_id=None,
        update_snapshot=False,
        cli_hyperparams={},
    )


def _model_path(tmp_path: Path) -> Path:
    return tmp_path / "models" / f"{ArchitectureType.RESNET18.value}_model.pth"


def test_failed_evaluation_keeps_model_and_names_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail() -> Dict[str, float]:
        raise RuntimeError("out of memory")

    errors: list[str] = []
    monkeypatch.setattr(
        trainer_module.logger, "error", lambda msg, *_a, **_k: errors.append(str(msg))
    )

    with pytest.raises(RuntimeError, match="out of memory"):
        _trainer(monkeypatch, _fail).train(_run_args(tmp_path))

    assert _model_path(tmp_path).read_bytes() == b"weights"
    assert errors == [
        _(
            "Evaluation after training failed. The trained model is complete and "
            "saved at: {model_path}"
        ).format(model_path=_model_path(tmp_path))
    ]


def test_cancelled_evaluation_keeps_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _cancel() -> Dict[str, float]:
        raise OperationCancelled()

    with capture_command_output(json_stdout=False) as output:
        with pytest.raises(OperationCancelled):
            _trainer(monkeypatch, _cancel).train(_run_args(tmp_path))
        record_error("cancelled", ErrorCode.CANCELLED)

    assert _model_path(tmp_path).is_file()
    envelope = json.loads(output.to_json("train", 130))
    assert envelope["partial_result"] == {"model_path": str(_model_path(tmp_path))}
    assert "result" not in envelope


def test_train_loader_is_released_before_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    released: list[bool] = []

    def _check() -> Dict[str, float]:
        released.append(trainer.framework_trainer.train_loader_ref() is None)
        return {"loss": 0.5}

    trainer = _trainer(monkeypatch, _check)

    assert trainer.train(_run_args(tmp_path)) == _model_path(tmp_path)
    assert released == [True]


@pytest.mark.parametrize(
    "requested, train_workers, val_workers", [(12, 4, 2), (3, 3, 2), (1, 1, 1), (0, 0, 0)]
)
def test_workers_are_capped_at_batch_count(
    two_class_classification_data_dir: Path,
    requested: int,
    train_workers: int,
    val_workers: int,
) -> None:
    """8 training and 4 validation images in batches of 2: 4 and 2 batches."""
    train_loader, val_loader = create_data_loaders(
        train_dir=two_class_classification_data_dir / "train",
        val_dir=two_class_classification_data_dir / "test",
        batch_size=2,
        num_workers=requested,
    )

    assert (train_loader.num_workers, val_loader.num_workers) == (train_workers, val_workers)
    assert train_loader.persistent_workers is (train_workers > 0)
    assert val_loader.persistent_workers is (val_workers > 0)
