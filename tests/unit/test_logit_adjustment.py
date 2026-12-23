"""
``class_weighting: logit_adjustment`` in the PyTorch objective and trainer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="PyTorch required")
nn = torch.nn

from mb.models.frameworks.pytorch import trainer as trainer_module  # noqa: E402
from mb.models.frameworks.pytorch.objectives import build_single_label_objective  # noqa: E402
from mb.models.types import ClassWeightingMode  # noqa: E402

pytestmark = pytest.mark.requires_torch

_CPU = torch.device("cpu")
_LOG_PRIORS = [math.log(0.9), math.log(0.1)]


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        return self.fc(x)


class _Loader(list):
    """Batches plus the ``dataset`` attributes the per-class counts are read from."""

    dataset = SimpleNamespace(
        classes=["common", "rare"], samples=[(f"{i}.jpg", 0) for i in range(9)] + [("r.jpg", 1)]
    )


def _loader(batches: int = 1) -> _Loader:
    return _Loader([(torch.zeros(10, 2), torch.tensor([0] * 9 + [1]))] * batches)


def _train(out: Path, mode: str, *, batches: int = 1) -> _Net:
    torch.manual_seed(0)
    model = _Net()
    trainer_module.PyTorchTrainer(device="cpu").train(
        model=model,
        train_loader=_loader(batches),  # type: ignore[arg-type]
        val_loader=_loader(),  # type: ignore[arg-type]
        hyperparams={
            "frozen_epochs": 1,
            "unfrozen_epochs": 0,
            "frozen_lr": 0.05,
            "class_weighting": mode,
        },
        output_dir=out,
    )
    return model


def test_training_loss_is_adjusted_and_eval_loss_is_not() -> None:
    objective = build_single_label_objective(None, _CPU, log_priors=_LOG_PRIORS)
    outputs = torch.zeros(1, 2)
    target = torch.tensor([1])

    assert objective.criterion(outputs, target).item() == pytest.approx(-math.log(0.1))
    assert objective.eval_criterion(outputs, target).item() == pytest.approx(math.log(2))
    assert objective.class_weighting == ClassWeightingMode.LOGIT_ADJUSTMENT
    assert objective.class_weights is None


def test_weights_and_log_priors_cannot_be_combined() -> None:
    with pytest.raises(ValueError):
        build_single_label_objective([1.0, 2.0], _CPU, log_priors=_LOG_PRIORS)


def test_trained_logits_do_not_carry_the_class_frequencies(tmp_path: Path) -> None:
    """
    With uninformative inputs, a plain loss learns the 9:1 frequencies; the adjusted one
    ends with equal logits.
    """
    gaps = {}
    for mode in ("none", "logit_adjustment"):
        logits = _train(tmp_path / mode, mode, batches=300)(torch.zeros(1, 2))[0]
        gaps[mode] = (logits[0] - logits[1]).item()

    assert gaps["none"] == pytest.approx(math.log(9), abs=0.3)
    assert gaps["logit_adjustment"] == pytest.approx(0.0, abs=0.3)


@pytest.mark.parametrize("mode", [m.value for m in ClassWeightingMode])
def test_checkpoint_records_the_mode(tmp_path: Path, mode: str) -> None:
    _train(tmp_path, mode)
    metadata = json.loads((tmp_path / "checkpoint_epoch_1.json").read_text(encoding="utf-8"))
    assert metadata["class_weighting"] == mode


@pytest.mark.parametrize(
    ("checkpoint", "current", "warns"),
    [
        ({"class_weighting": "logit_adjustment"}, "logit_adjustment", False),
        ({"class_weighting": "inverse_frequency"}, "logit_adjustment", True),
        ({"class_weights": [1.0, 2.0]}, "logit_adjustment", True),
        ({"class_weights": [1.0, 2.0]}, "inverse_frequency", False),
        ({"class_weights": None}, "none", False),
    ],
)
def test_resume_warns_when_the_mode_changed(
    monkeypatch: pytest.MonkeyPatch, checkpoint: dict, current: str, warns: bool
) -> None:
    messages: list = []
    monkeypatch.setattr(
        trainer_module.logger, "warning", lambda msg, *args, **kwargs: messages.append(msg)
    )
    trainer_module.PyTorchTrainer(device="cpu")._warn_if_weighting_changed(
        checkpoint, ClassWeightingMode(current)
    )
    assert bool(messages) == warns
