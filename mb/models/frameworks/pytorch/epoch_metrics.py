"""
Per-epoch validation record for single-label training: confusion matrix and per-class
precision/recall.

Each finished epoch appends one JSON line to ``epoch_metrics.jsonl`` in the run's output
directory, so an interrupted run keeps every epoch it completed.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

EPOCH_METRICS_FILENAME = "epoch_metrics.jsonl"


def per_class_precision_recall(matrix: Sequence[Sequence[int]]) -> Dict[str, List[float]]:
    """Precision and recall per class from a matrix with rows = true, columns = predicted.

    A zero denominator gives 0.0: recall for a class absent from the split, precision for
    a class the model never predicted.
    """
    n = len(matrix)
    precision: List[float] = []
    recall: List[float] = []
    for i in range(n):
        tp = matrix[i][i]
        predicted = sum(row[i] for row in matrix)
        support = sum(matrix[i])
        precision.append(tp / predicted if predicted else 0.0)
        recall.append(tp / support if support else 0.0)
    return {"precision": precision, "recall": recall}


def _names_for(matrix: Sequence[Sequence[int]], class_names: Optional[Sequence[str]]) -> List[str]:
    if class_names and len(class_names) == len(matrix):
        return [str(n) for n in class_names]
    return [str(i) for i in range(len(matrix))]


def build_epoch_record(
    *,
    epoch: int,
    phase: str,
    phase_epoch: int,
    train_loss: float,
    train_metric: float,
    val_loss: float,
    val_metric: float,
    confusion: Optional[List[List[int]]],
    class_names: Optional[Sequence[str]],
) -> Dict[str, Any]:
    """One epoch's record; the confusion fields are present only when *confusion* is given."""
    record: Dict[str, Any] = {
        "epoch": epoch,
        "phase": phase,
        "phase_epoch": phase_epoch,
        "train_loss": float(train_loss),
        "train_metric": float(train_metric),
        "val_loss": float(val_loss),
        "val_metric": float(val_metric),
        "saved_at": datetime.now().isoformat(),
    }
    if confusion:
        stats = per_class_precision_recall(confusion)
        record["class_names"] = _names_for(confusion, class_names)
        record["confusion_matrix"] = confusion
        record["per_class_precision"] = stats["precision"]
        record["per_class_recall"] = stats["recall"]
    return record


def append_epoch_record(path: Path, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def format_recall_line(record: Dict[str, Any]) -> str:
    pairs = zip(record["class_names"], record["per_class_recall"])
    return "  Val recall: " + ", ".join(f"{name} {100 * r:.1f}" for name, r in pairs)


def format_confusion_matrix(record: Dict[str, Any]) -> str:
    """Plain-text table, rows = true class, columns = predicted class."""
    names = record["class_names"]
    matrix = record["confusion_matrix"]
    width = max([len(n) for n in names] + [len(str(v)) for row in matrix for v in row])
    header = " " * width + " | " + " ".join(n.rjust(width) for n in names)
    lines = [header, "-" * len(header)]
    for name, row in zip(names, matrix):
        lines.append(name.rjust(width) + " | " + " ".join(str(v).rjust(width) for v in row))
    return "\n".join(lines)
