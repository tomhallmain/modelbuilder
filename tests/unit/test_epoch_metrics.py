"""Per-epoch confusion matrix: counting, per-class stats, and the JSONL record train() writes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="PyTorch required for epoch metric tests")
nn = torch.nn

from mb.models.frameworks.pytorch.epoch_metrics import (  # noqa: E402
    EPOCH_METRICS_FILENAME,
    per_class_precision_recall,
)
from mb.models.frameworks.pytorch.objectives import SingleLabelAccuracy  # noqa: E402

pytestmark = pytest.mark.requires_torch


def _logits_for(predicted: list[int], n: int) -> torch.Tensor:
    out = torch.zeros(len(predicted), n)
    out[torch.arange(len(predicted)), torch.tensor(predicted)] = 1.0
    return out


def test_accuracy_counts_confusion_matrix_across_batches() -> None:
    metric = SingleLabelAccuracy()
    assert metric.confusion_matrix() is None

    metric.update(_logits_for([0, 1, 2], 3), torch.tensor([0, 1, 1]))
    metric.update(_logits_for([2, 0], 3), torch.tensor([2, 2]))

    assert metric.confusion_matrix() == [
        [1, 0, 0],
        [0, 1, 1],
        [1, 0, 1],
    ]
    assert metric.value() == pytest.approx(100.0 * 3 / 5)


def test_per_class_stats_give_zero_for_empty_denominators() -> None:
    # Class 2 is absent from the split and never predicted.
    stats = per_class_precision_recall([[3, 1, 0], [2, 2, 0], [0, 0, 0]])
    assert stats["recall"] == pytest.approx([0.75, 0.5, 0.0])
    assert stats["precision"] == pytest.approx([0.6, 2 / 3, 0.0])


class _NamedTensorDataset(torch.utils.data.TensorDataset):
    classes = ["a", "b"]


class _Head(nn.Module):
    """Predicts the index of the larger input value."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(2, 2)
        with torch.no_grad():
            self.fc.weight.copy_(torch.eye(2))
            self.fc.bias.zero_()

    def forward(self, x):
        return self.fc(x)


def test_train_writes_one_record_per_epoch_and_replaces_a_stale_file(
    monkeypatch, tmp_path: Path
) -> None:
    from mb.models.frameworks.pytorch.trainer import PyTorchTrainer

    stale = tmp_path / EPOCH_METRICS_FILENAME
    stale.write_text('{"epoch": 99}\n', encoding="utf-8")

    val_data = _NamedTensorDataset(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        torch.tensor([0, 1, 1]),
    )
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=2)

    trainer = PyTorchTrainer(device="cpu")
    monkeypatch.setattr(trainer, "_train_epoch", lambda *a, **k: (0.1, 50.0))
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda *a, **k: None)
    trainer.train(
        model=_Head(),
        train_loader=[0],  # type: ignore[arg-type]
        val_loader=val_loader,
        hyperparams={"frozen_epochs": 1, "unfrozen_epochs": 1, "frozen_lr": 0.001},
        output_dir=tmp_path,
    )

    records = [json.loads(line) for line in stale.read_text(encoding="utf-8").splitlines()]
    assert [(r["epoch"], r["phase"], r["phase_epoch"]) for r in records] == [
        (1, "frozen", 1),
        (2, "unfrozen", 1),
    ]
    for record in records:
        assert record["class_names"] == ["a", "b"]
        assert record["confusion_matrix"] == [[1, 0], [1, 1]]
        assert record["per_class_recall"] == pytest.approx([1.0, 0.5])
        assert record["per_class_precision"] == pytest.approx([0.5, 1.0])
        assert record["val_metric"] == pytest.approx(100.0 * 2 / 3)
