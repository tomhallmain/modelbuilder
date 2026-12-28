"""
Positive / negative grouping of classes for ``--positive-classes``.

The named classes form the positive group and every other class the negative one. Predictions
are still the single most likely class; only errors that cross the group boundary count here.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from mb.evaluate._contracts import BinaryGroupMetrics, NegativeBonusResult
from mb.models.types import LabelMode
from mb.utils.command_output import fail
from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)

# Logit units; a negative step favors the positive classes.
NEGATIVE_BONUS_STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def positive_class_indices(
    positive_classes: Iterable[str], class_names: Sequence[str]
) -> frozenset[int]:
    """
    Indices of *positive_classes* in *class_names*; empty when no grouping was requested.

    Raises ``ValueError`` for a name that is not a class, or when no class is left to be
    negative.
    """
    wanted = set(positive_classes)
    unknown = sorted(wanted - set(class_names))
    if unknown:
        raise ValueError(
            _("Unknown --positive-classes: {unknown}. Classes in the data: {known}").format(
                unknown=", ".join(unknown), known=", ".join(class_names)
            )
        )
    if wanted and len(wanted) == len(class_names):
        raise ValueError(_("--positive-classes must leave at least one class as negative."))
    return frozenset(i for i, name in enumerate(class_names) if name in wanted)


def binary_group_metrics(
    confusion_matrix: Sequence[Sequence[int]],
    class_names: Sequence[str],
    positive: frozenset[int],
) -> Optional[BinaryGroupMetrics]:
    """Collapse a confusion matrix (rows = true class) to two groups; None without grouping."""
    if not positive:
        return None
    tp = fp = fn = tn = within = 0
    for i, row in enumerate(confusion_matrix):
        for j, value in enumerate(row):
            count = int(value)
            if i in positive:
                if j in positive:
                    tp += count
                else:
                    fn += count
            elif j in positive:
                fp += count
            else:
                tn += count
            if i != j and (i in positive) == (j in positive):
                within += count
    return BinaryGroupMetrics(
        positive_classes=[n for i, n in enumerate(class_names) if i in positive],
        negative_classes=[n for i, n in enumerate(class_names) if i not in positive],
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        within_group_errors=within,
    )


def negative_bonus_sweep(
    logits: np.ndarray,
    y_true: np.ndarray,
    class_names: Sequence[str],
    positive: frozenset[int],
) -> list[NegativeBonusResult]:
    """
    Results for each of :data:`NEGATIVE_BONUS_STEPS` added to the negative classes' logits.

    *logits* is ``images x classes``; log-probabilities give the same result, since only
    differences between classes matter. Empty without grouping.
    """
    if not positive:
        return []
    n_classes = len(class_names)
    is_negative = np.array([i not in positive for i in range(n_classes)], dtype=np.float64)
    scores = np.asarray(logits, dtype=np.float64)
    results = []
    for bonus in NEGATIVE_BONUS_STEPS:
        predicted = np.argmax(scores + bonus * is_negative, axis=1)
        matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
        np.add.at(matrix, (y_true, predicted), 1)
        binary = binary_group_metrics(matrix.tolist(), class_names, positive)
        assert binary is not None
        accuracy = 100.0 * float(np.trace(matrix)) / max(len(scores), 1)
        results.append(NegativeBonusResult(bonus, accuracy, binary))
    return results


def format_negative_bonus(results: Sequence[NegativeBonusResult]) -> list[str]:
    """Table of missed positives against false alarms, one line per bonus."""
    lines = [
        _("If a bonus were added to the logits of the negative classes (0 = model as it is):"),
        f"{_('bonus'):>8}{_('missed'):>12}{_('false alarms'):>16}"
        f"{_('confused'):>14}{_('accuracy'):>14}",
    ]
    for r in results:
        b = r.binary
        lines.append(
            f"{r.bonus:>+8.1f}{100.0 * b.false_negative_rate:>11.2f}%"
            f"{100.0 * b.false_positive_rate:>15.2f}%{100.0 * b.error_rate:>13.2f}%"
            f"{r.accuracy_percent:>13.2f}%"
        )
    return lines


def format_binary_group(metrics: BinaryGroupMetrics, title: Optional[str] = None) -> list[str]:
    """Human-readable lines for one model's positive / negative result."""
    m = metrics
    return [
        title if title is not None else _("Positive vs negative classes:"),
        _("  positive: {names}").format(names=", ".join(m.positive_classes)),
        _("  negative: {names}").format(names=", ".join(m.negative_classes)),
        _("  positives predicted as negative: {n} of {total} ({pct:.2f}%)").format(
            n=m.false_negatives, total=m.n_positive, pct=100.0 * m.false_negative_rate
        ),
        _("  negatives predicted as positive: {n} of {total} ({pct:.2f}%)").format(
            n=m.false_positives, total=m.n_negative, pct=100.0 * m.false_positive_rate
        ),
        _("  confused in total: {n} of {total} ({pct:.2f}%)").format(
            n=m.errors, total=m.n_samples, pct=100.0 * m.error_rate
        ),
        _("  precision {p:.4f}, recall {r:.4f}, F1 {f1:.4f}").format(
            p=m.precision, r=m.recall, f1=m.f1
        ),
        _("  confusions within a group (not counted above): {n}").format(
            n=m.within_group_errors
        ),
    ]


def require_single_label(positive_classes: Iterable[str], label_mode: LabelMode) -> None:
    """Raise ``ValueError`` when grouping is requested for multi-label scoring."""
    if tuple(positive_classes) and label_mode == LabelMode.MULTI_LABEL:
        raise ValueError(_("--positive-classes requires --label-mode single_label."))


def dry_run_positive_classes_ok(args: Namespace, data_dir: Path) -> bool:
    """Check ``--positive-classes`` against the class folders in *data_dir*, logging a problem."""
    names = getattr(args, "positive_classes", None) or ()
    if not names:
        return True
    try:
        mode = LabelMode.try_from(getattr(args, "label_mode", None)) or LabelMode.get_default()
        require_single_label(names, mode)
        positive_class_indices(names, sorted(d.name for d in data_dir.iterdir() if d.is_dir()))
    except ValueError as e:
        fail(logger, str(e), exc=e)
        return False
    return True
