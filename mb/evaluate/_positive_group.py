"""
Positive / negative grouping of classes for ``--positive-classes``.

The named classes form the positive group and every other class the negative one. Predictions
are still the single most likely class; only errors that cross the group boundary count here.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Iterable, Optional, Sequence

from mb.evaluate._contracts import BinaryGroupMetrics
from mb.models.types import LabelMode
from mb.utils.command_output import fail
from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)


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
