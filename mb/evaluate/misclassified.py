"""
``mb evaluate misclassified`` — list samples whose predicted class differs from the folder label.

Only :class:`~mb.models.types.ModelType.IMAGE_CLASSIFICATION` is implemented; other model
types raise :class:`NotImplementedError`. Load or shape failures are reported with guidance
that the checkpoint may not match this subcommand or the dataset layout.
"""

from __future__ import annotations

import csv
from argparse import Namespace
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from mb.cancellation import OperationCancelled
from mb.evaluate._contracts import ExplainOptions, MisclassifiedListing, MetricsRequest
from mb.evaluate._positive_group import dry_run_positive_classes_ok, format_binary_group
from mb.evaluate.metrics import build_metrics_request
from mb.models.types import EvaluateSubcommand, FrameworkType, ModelType
from mb.utils.command_output import ErrorCode, fail, show_result
from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)


def run_misclassified(
    request: MetricsRequest,
    *,
    max_report: Optional[int] = None,
    explain: Optional[ExplainOptions] = None,
) -> MisclassifiedListing:
    """
    Run misclassified listing for the given :attr:`MetricsRequest.model_type`.

    Today only :class:`~mb.models.types.ModelType.IMAGE_CLASSIFICATION` is implemented.
    """
    mt = request.model_type
    if mt == ModelType.IMAGE_CLASSIFICATION:
        from mb.evaluate.classification.image_misclassified import (
            run_image_classification_misclassified,
        )

        return run_image_classification_misclassified(
            request, max_report=max_report, explain=explain
        )
    if mt == ModelType.OBJECT_DETECTION:
        raise NotImplementedError(_("Object detection misclassified listing is not implemented yet."))
    raise ValueError(_("Unsupported model type for misclassified: {t}").format(t=mt.value))


def format_misclassified_listing(listing: MisclassifiedListing) -> str:
    """Human-readable summary and TSV body (path, true_label, predicted_label, confidence)."""
    lines: list[str] = [
        _("Model: {path}").format(path=listing.model_path),
        _("Data: {path}").format(path=listing.data_dir),
        _("Framework: {fw}").format(fw=listing.framework.value),
        _("Scanned images: {n}").format(n=listing.n_scanned),
        _("Misclassified (total): {m}").format(m=listing.n_misclassified),
    ]
    if listing.binary is not None:
        lines.append("")
        lines.extend(format_binary_group(listing.binary))
        lines.append("")
        lines.append(_("Rows are limited to images predicted in the other group."))
    lines.append(_("Rows printed: {k}").format(k=len(listing.samples)))
    if len(listing.samples) < listing.n_listable:
        lines.append(
            _("(Increase --max-report to print more rows; totals above are for the full split.)")
        )
    lines.append("")
    lines.append("path\ttrue_label\tpredicted_label\tconfidence")
    for s in listing.samples:
        lines.append(f"{s.path}\t{s.true_label}\t{s.predicted_label}\t{s.confidence:.6f}")
    return "\n".join(lines)


OriginLookup = Callable[[str], Tuple[str, str]]


def snapshot_origin_lookup(snapshot: Any, data_dir: Path) -> OriginLookup:
    """
    Map an image under *data_dir* (a split folder such as ``dataset/test``) to its original
    and converted files, using the snapshot record with the matching dataset path.

    The snapshot stores dataset paths relative to the split's parent (``test/<class>/<file>``),
    and original and converted paths relative to its raw data directory, against which they
    are resolved here. An image without a record maps to two empty strings.
    """
    dataset_root = Path(data_dir).resolve().parent
    raw_dir = getattr(snapshot, "raw_data_directory", None)
    raw_root = Path(raw_dir) if raw_dir else None

    def stage_path(record: Dict[str, Any], stage: str) -> str:
        info = record.get(stage)
        rel = info.get("path") if isinstance(info, dict) else None
        if not rel:
            return ""
        rel_path = Path(str(rel).replace("\\", "/"))
        return str(raw_root / rel_path) if raw_root else str(rel_path)

    def lookup(image_path: str) -> Tuple[str, str]:
        try:
            rel = Path(image_path).resolve().relative_to(dataset_root).as_posix()
        except ValueError:
            return "", ""
        record = snapshot.record_for_dataset_path(rel)
        if not isinstance(record, dict):
            return "", ""
        return stage_path(record, "original"), stage_path(record, "converted")

    return lookup


def load_origin_lookup(data_dir: Path, snapshot_path: Optional[Path]) -> Optional[OriginLookup]:
    """
    Origin lookup from *snapshot_path*, or from the latest ``snapshot_*.json`` in the dataset
    folder (*data_dir*'s parent, where create-dataset saves it). ``None`` when none loads.
    """
    from mb.utils.snapshot import UnifiedSnapshot, find_unified_snapshot

    if snapshot_path is not None:
        snapshot = UnifiedSnapshot.load(Path(snapshot_path).expanduser().resolve(), silent=True)
        if snapshot is None:
            logger.warning(
                _("Could not load snapshot {path}; the CSV will have no original or converted "
                  "paths").format(path=snapshot_path))
            return None
    else:
        dataset_root = Path(data_dir).resolve().parent
        snapshot = find_unified_snapshot([dataset_root], run_id=None, logger=None)
        if snapshot is None:
            logger.warning(
                _("No snapshot found in {path}; the CSV will have no original or converted "
                  "paths (pass --snapshot to choose one)").format(path=dataset_root))
            return None
    logger.info(_("Original and converted paths from snapshot run {run_id}").format(
        run_id=snapshot.run_id))
    return snapshot_origin_lookup(snapshot, data_dir)


def explain_options_from_args(args: Namespace) -> Optional[ExplainOptions]:
    """
    Heatmap options from the CLI namespace; ``None`` without ``--explain-dir``.

    Raises ``ValueError`` when ``--explain-max`` is given on its own.
    """
    out_dir = getattr(args, "explain_dir", None)
    limit = getattr(args, "explain_max", None)
    if out_dir is None:
        if limit is not None:
            raise ValueError(_("--explain-max requires --explain-dir."))
        return None
    path = Path(out_dir).expanduser().resolve()
    return ExplainOptions(path) if limit is None else ExplainOptions(path, max_images=int(limit))


def _write_misclassified_csv(
    path: Path,
    listing: MisclassifiedListing,
    origins: Optional[OriginLookup] = None,
    *,
    with_explanations: bool = False,
) -> None:
    """
    Write the listing. *origins* adds ``original_path`` and ``converted_path`` columns,
    *with_explanations* an ``explanation_path`` column (empty for images without a heatmap).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["path", "true_label", "predicted_label", "confidence"]
        if origins is not None:
            header += ["original_path", "converted_path"]
        if with_explanations:
            header.append("explanation_path")
        w.writerow(header)
        for s in listing.samples:
            row = [s.path, s.true_label, s.predicted_label, f"{s.confidence:.6f}"]
            if origins is not None:
                row += list(origins(s.path))
            if with_explanations:
                row.append(s.explanation_path or "")
            w.writerow(row)


def run_evaluate_misclassified_cli(args: Namespace) -> int:
    """CLI implementation for ``mb evaluate misclassified`` (returns process exit code)."""
    sub = EvaluateSubcommand.MISCLASSIFIED.value
    try:
        explain = explain_options_from_args(args)
    except ValueError as e:
        return fail(logger, str(e), exc=e)
    if getattr(args, "dry_run", False):
        if not Path(args.model).expanduser().resolve().is_file():
            return fail(
                logger,
                _("Model file not found: {path}").format(path=args.model),
                code=ErrorCode.NOT_FOUND,
            )
        data_dir = Path(args.data_dir).expanduser().resolve()
        if not data_dir.is_dir():
            return fail(
                logger,
                _("Data directory not found: {path}").format(path=data_dir),
                code=ErrorCode.NOT_FOUND,
            )
        if not dry_run_positive_classes_ok(args, data_dir):
            return 1
        from mb.conversion.converters import detect_model_framework

        fw = detect_model_framework(Path(args.model).expanduser().resolve())
        if fw == "pytorch" and not getattr(args, "architecture", None):
            return fail(
                logger,
                _("--architecture is required for PyTorch models in dry-run validation."),
                code=ErrorCode.INVALID_INPUT,
            )
        if explain is not None:
            from mb.evaluate.classification.image_explain import check_explain_options

            hinted = FrameworkType.try_from(getattr(args, "framework", None))
            try:
                check_explain_options(
                    explain, data_dir, hinted or FrameworkType.try_from(fw), args.architecture
                )
            except ValueError as e:
                return fail(logger, str(e), exc=e)
        logger.info(
            _("Dry-run OK: would list misclassified for model {model} on {data} (framework={fw})").format(
                model=args.model, data=args.data_dir, fw=fw or "?"
            )
        )
        show_result({"dry_run": True, "framework": fw})
        return 0

    req = build_metrics_request(args)
    if not req.model_path.is_file():
        return fail(
            logger,
            _("Model file not found: {path}").format(path=req.model_path),
            code=ErrorCode.NOT_FOUND,
        )
    if not req.data_dir.is_dir():
        return fail(
            logger,
            _("Data directory not found: {path}").format(path=req.data_dir),
            code=ErrorCode.NOT_FOUND,
        )

    max_report = getattr(args, "max_report", None)
    out_path = getattr(args, "output", None)
    if max_report is not None and max_report < 1:
        return fail(
            logger,
            _("--max-report must be at least 1 when provided."),
            code=ErrorCode.INVALID_INPUT,
        )

    hint = _(
        "Misclassified evaluation failed for model type {mt} (subcommand {sub}). "
        "This flow only supports image classification checkpoints that match the dataset layout, "
        "--architecture (PyTorch), and class counts. Underlying error: {err}"
    )

    try:
        listing = run_misclassified(req, max_report=max_report, explain=explain)
    except OperationCancelled:
        raise
    except NotImplementedError as e:
        return fail(logger, str(e), exc=e)
    except (RuntimeError, ValueError) as e:
        return fail(
            logger,
            hint.format(mt=req.model_type.value, sub=sub, err=e),
            exc_info=getattr(args, "verbose", False),
            exc=e,
        )
    except ImportError as e:
        return fail(
            logger,
            _("Import error during misclassified evaluation: {err}").format(err=e),
            exc=e,
        )
    except Exception as e:
        return fail(
            logger,
            hint.format(mt=req.model_type.value, sub=sub, err=e),
            exc_info=getattr(args, "verbose", False),
            exc=e,
        )

    if out_path:
        origins = load_origin_lookup(req.data_dir, getattr(args, "snapshot", None))
        _write_misclassified_csv(
            Path(out_path).expanduser().resolve(),
            listing,
            origins,
            with_explanations=explain is not None,
        )
        logger.info(_("Wrote {n} rows to {path}").format(n=len(listing.samples), path=out_path))
    show_result(
        {**listing.to_jsonable(), "output": Path(out_path).expanduser().resolve() if out_path else None},
        format_misclassified_listing(listing),
    )
    return 0
