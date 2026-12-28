"""
``mb evaluate metrics`` — public entry points and CLI adapter.

Model-type dispatch lives in :func:`run_metrics`; image-classification backends live under
``mb.evaluate.classification``.
"""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Optional, Tuple, Union

from mb.cancellation import OperationCancelled
from mb.evaluate._contracts import (
    ClassificationMetricsReport,
    MetricsRequest,
    MultiLabelClassificationMetricsReport,
)
from mb.evaluate._positive_group import (
    dry_run_positive_classes_ok,
    format_binary_group,
    format_negative_bonus,
    require_single_label,
)
from mb.models.preprocessing import default_image_size_for
from mb.models.types import FrameworkType, LabelMode, ModelType
from mb.utils.command_output import ErrorCode, fail, show_result
from mb.utils.job_dir import job_cancel_event, job_progress
from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)

MetricsReport = Union[ClassificationMetricsReport, MultiLabelClassificationMetricsReport]
"""Either report shape; which one comes back follows the request's label mode."""


def run_metrics(request: MetricsRequest) -> MetricsReport:
    """
    Run dataset-level metrics for the given :attr:`MetricsRequest.model_type`.

    Today only :class:`~mb.models.types.ModelType.IMAGE_CLASSIFICATION` is implemented.
    Its :attr:`MetricsRequest.label_mode` selects between the single-label report (accuracy
    and a confusion matrix) and the multi-label one (per-label counts and F1).
    """
    mt = request.model_type
    if mt == ModelType.IMAGE_CLASSIFICATION:
        require_single_label(request.positive_classes, request.label_mode)
        if request.label_mode == LabelMode.MULTI_LABEL:
            from mb.evaluate.classification.image_multilabel_metrics import (
                run_multilabel_metrics,
            )

            return run_multilabel_metrics(request)

        from mb.evaluate.classification.image_metrics import run_image_classification_metrics

        return run_image_classification_metrics(request)
    if mt == ModelType.OBJECT_DETECTION:
        raise NotImplementedError(_("Object detection metrics are not implemented yet."))
    raise ValueError(_("Unsupported model type for metrics: {t}").format(t=mt.value))


def format_metrics_report(report: MetricsReport) -> str:
    """Human-readable block for either report shape."""
    if isinstance(report, MultiLabelClassificationMetricsReport):
        from mb.evaluate.classification.image_multilabel_metrics import (
            format_multilabel_report,
        )

        return format_multilabel_report(report)
    return format_classification_report(report)


def format_classification_report(report: ClassificationMetricsReport) -> str:
    """Human-readable block for stdout or logs."""
    lines: list[str] = [
        _("Model: {path}").format(path=report.model_path),
        _("Data: {path}").format(path=report.data_dir),
        _("Framework: {fw}").format(fw=report.framework.value),
        _("Samples: {n}").format(n=report.n_samples),
        _("Top-1 accuracy: {acc:.2f}%").format(acc=report.accuracy_percent),
    ]
    if report.avg_loss is not None:
        lines.append(_("Average loss: {loss:.4f}").format(loss=report.avg_loss))
    lines.append("")

    per_class = report.per_class_metrics()
    if per_class:
        # A single flat accuracy figure hides how a model performs on its rarest classes,
        # which for an imbalanced multi-class set is usually the number that matters.
        lines.append(_("Classification report:"))
        header = (
            f"{_('class'):<16}{_('precision'):>10}{_('recall'):>10}"
            f"{_('f1'):>10}{_('support'):>10}{_('predicted'):>11}"
        )
        lines.append(header)
        for m in per_class:
            lines.append(
                f"{m.name[:16]:<16}{m.precision:>10.4f}{m.recall:>10.4f}"
                f"{m.f1:>10.4f}{m.support:>10d}{m.predicted:>11d}"
            )
        macro = report.macro_averages()
        weighted = report.weighted_averages()
        if macro is not None:
            lines.append(
                f"{_('macro avg'):<16}{macro.precision:>10.4f}{macro.recall:>10.4f}"
                f"{macro.f1:>10.4f}"
            )
        if weighted is not None:
            lines.append(
                f"{_('weighted avg'):<16}{weighted.precision:>10.4f}{weighted.recall:>10.4f}"
                f"{weighted.f1:>10.4f}"
            )
        if macro is not None and macro.n_classes != len(per_class):
            lines.append(
                _("Averages exclude {n} class(es) with no samples in this split.").format(
                    n=len(per_class) - macro.n_classes
                )
            )
    else:
        lines.append(_("Per-class correct / total:"))
        for name, c, t in zip(report.class_names, report.per_class_correct, report.per_class_total):
            pct = 100.0 * c / max(t, 1)
            lines.append(f"  {name}: {c}/{t} ({pct:.1f}%)")
    lines.append("")
    if report.binary is not None:
        lines.extend(format_binary_group(report.binary))
        lines.append("")
    if report.negative_bonus:
        lines.extend(format_negative_bonus(report.negative_bonus))
        lines.append("")
    lines.append(_("Confusion matrix (rows=true class, cols=predicted):"))
    header = " " * 12 + " ".join(f"{n[:8]:>8}" for n in report.class_names)
    lines.append(header)
    for i, row in enumerate(report.confusion_matrix):
        rn = report.class_names[i][:8]
        lines.append(f"{rn:12}" + " ".join(f"{v:8d}" for v in row))
    return "\n".join(lines)


def evaluation_image_size(requested: Optional[int], architecture: Optional[str]) -> int:
    """
    Input size to evaluate *architecture* at.

    An explicit *requested* size is used as given. Otherwise a resolution-locked backbone
    gets its native size and every other architecture gets 224, the long-standing default.
    """
    if requested is not None:
        return int(requested)
    return default_image_size_for(architecture, 224)


def build_metrics_request(args: Namespace) -> MetricsRequest:
    """Build a :class:`MetricsRequest` from argparse ``metrics`` subcommand namespace."""
    return MetricsRequest(
        model_path=Path(args.model).expanduser().resolve(),
        data_dir=Path(args.data_dir).expanduser().resolve(),
        model_type=ModelType.from_pipeline_value(getattr(args, "model_type", None)),
        framework=FrameworkType.try_from(args.framework) if getattr(args, "framework", None) else None,
        architecture=getattr(args, "architecture", None),
        num_classes=getattr(args, "num_classes", None),
        image_size=evaluation_image_size(
            getattr(args, "image_size", None), getattr(args, "architecture", None)
        ),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        device=getattr(args, "device", None),
        label_mode=LabelMode.try_from(getattr(args, "label_mode", None))
        or LabelMode.get_default(),
        tune_thresholds=bool(getattr(args, "tune_thresholds", False)),
        positive_classes=tuple(getattr(args, "positive_classes", None) or ()),
        cancel_event=job_cancel_event(),
        progress=job_progress(),
    )


def run_evaluate_metrics(args: Namespace) -> Tuple[int, Optional[MetricsReport]]:
    """
    Core ``mb evaluate metrics`` logic: validate arguments and run metrics.

    Returns ``(exit_code, report)``; ``report`` is ``None`` for dry-run or failure.
    CLI callers should use :func:`run_evaluate_metrics_cli`, which also prints/logs the
    result. Other callers (e.g. the Evaluate GUI page) can use this directly to get the
    structured :class:`ClassificationMetricsReport` (e.g. for a confusion matrix viewer)
    without re-running inference or scraping CLI stdout.
    """
    if getattr(args, "dry_run", False):
        if not Path(args.model).expanduser().resolve().is_file():
            return fail(
                logger,
                _("Model file not found: {path}").format(path=args.model),
                code=ErrorCode.NOT_FOUND,
            ), None
        data_dir = Path(args.data_dir).expanduser().resolve()
        if not data_dir.is_dir():
            return fail(
                logger,
                _("Data directory not found: {path}").format(path=data_dir),
                code=ErrorCode.NOT_FOUND,
            ), None
        if not dry_run_positive_classes_ok(args, data_dir):
            return 1, None
        from mb.conversion.converters import detect_model_framework

        fw = detect_model_framework(Path(args.model).expanduser().resolve())
        if fw == "pytorch" and not getattr(args, "architecture", None):
            return fail(
                logger,
                _("--architecture is required for PyTorch models in dry-run validation."),
                code=ErrorCode.INVALID_INPUT,
            ), None
        logger.info(
            _("Dry-run OK: would score model {model} on {data} (framework={fw})").format(
                model=args.model, data=args.data_dir, fw=fw or "?"
            )
        )
        show_result({"dry_run": True, "framework": fw})
        return 0, None

    req = build_metrics_request(args)
    if not req.model_path.is_file():
        return fail(
            logger,
            _("Model file not found: {path}").format(path=req.model_path),
            code=ErrorCode.NOT_FOUND,
        ), None
    if not req.data_dir.is_dir():
        return fail(
            logger,
            _("Data directory not found: {path}").format(path=req.data_dir),
            code=ErrorCode.NOT_FOUND,
        ), None

    try:
        report = run_metrics(req)
    except OperationCancelled:
        raise
    except NotImplementedError as e:
        return fail(logger, str(e), exc=e), None
    except (RuntimeError, ValueError) as e:
        return fail(logger, str(e), exc=e), None
    except ImportError as e:
        return fail(logger, _("Import error during evaluation: {err}").format(err=e), exc=e), None
    except Exception as e:
        return fail(
            logger,
            _("Evaluation failed: {err}").format(err=e),
            exc=e,
            exc_info=args.verbose,
        ), None

    return 0, report


def run_evaluate_metrics_cli(args: Namespace) -> int:
    """CLI implementation for ``mb evaluate metrics`` (returns process exit code)."""
    code, report = run_evaluate_metrics(args)
    if report is not None:
        show_result(report.to_jsonable(), format_metrics_report(report))
        logger.debug(json.dumps(report.to_jsonable()))
    return code
