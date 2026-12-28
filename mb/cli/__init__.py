"""
Command-line interface for Model Builder.

This module provides the main CLI entry point and subcommand structure.
"""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional
import logging

from mb import __version__
from mb.cancellation import OperationCancelled, check_cancel_event
from mb.pipeline_config import (
    data_class_layout_defaults,
    gather_pipeline_defaults,
    get_pipeline_config,
    pipeline_path,
    reload_pipeline_config,
    resolve_create_dataset_cli,
    resolve_fix_jpeg_raw_data_dir_cli,
    resolve_model_type_cli,
)
from mb.cli.parsing.mcp import MCP_COMMAND
from mb.utils.app_paths import IS_BUILD
from mb.utils.constants import ModelBuilderTaskType
from mb.utils import sleep_prevention
from mb.utils.command_output import (
    CommandOutput,
    ErrorCode,
    capture_command_output,
    fail,
    record_error,
    show_result,
)
from mb.utils.job_dir import JobDir, job_cancel_event, job_progress
from mb.utils.logging_setup import get_logger, setup_logging
from mb.utils.torch_loading import unsafe_torch_loading
from mb.utils.translations import _

# Import data processing modules
from mb.data.gather import ImageGatherer
from mb.data.convert import ImageConverter
from mb.data.deduplicate import ImageDeduplicator
from mb.data.upscale import ImageUpscaler
from mb.data.dataset import DatasetCreator
from mb.info_inspect import (
    dataset_info,
    format_dataset_info,
    format_model_info,
    model_info,
)

# Import training modules
from mb.training.run_args import TrainingRunArgs, load_training_run_args_json
from mb.models.types import (
    ArchitectureType,
    ConversionTargetFormat,
    EvaluateSubcommand,
    ExportSubcommand,
    FrameworkType,
    InfoSubcommand,
    LabelMode,
    ModelBuildStepCommand,
    ModelType,
    TextSubcommand,
)

logger = get_logger(__name__)

# Commands that can run long enough for the machine to idle-sleep mid-run. SYSTEM
# only: the display may still turn off.
_KEEP_AWAKE_COMMANDS = frozenset(
    t.value
    for t in (
        ModelBuilderTaskType.DATA,
        ModelBuilderTaskType.TRAIN,
        ModelBuilderTaskType.CONVERT,
        ModelBuilderTaskType.EVALUATE,
        ModelBuilderTaskType.TEXT,
    )
)


def create_parser() -> argparse.ArgumentParser:
    """Create the main argument parser."""
    from mb.cli.parsing import register_subparsers

    parser = argparse.ArgumentParser(
        prog="mb",
        description=_("Model Builder - A unified CLI for building ML models"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help=_("Path to configuration file (YAML)"),
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help=_("Enable verbose logging"),
    )
    subparsers = parser.add_subparsers(
        dest="command",
        help=_("Available commands"),
        metavar="COMMAND",
    )
    register_subparsers(subparsers)
    return parser


def _fill_data_path_defaults(args, *, data_dir: bool = False) -> None:
    """Fill ``--raw-data-dir`` (and ``--data-dir`` when *data_dir*) left unset from the
    active pipeline config. Call after :func:`reload_pipeline_config`."""
    if getattr(args, "raw_data_dir", None) is None:
        args.raw_data_dir = gather_pipeline_defaults()["raw_data_dir"]
    if data_dir and getattr(args, "data_dir", None) is None:
        args.data_dir = get_pipeline_config().path("data.data_dir", "data")


def handle_data_gather(args):
    """Handle 'mb data gather' command."""
    try:
        reload_pipeline_config(getattr(args, "config", None), force=True)
        # Validate subdirectories
        if not args.subdirs:
            return fail(
                logger,
                _("Please specify valid subdirectories using --subdirs argument"),
                code=ErrorCode.INVALID_INPUT,
            )
        
        # Parse subdirectory weights if provided
        subdir_weights = {}
        if hasattr(args, 'subdir_weights') and args.subdir_weights:
            for pair in args.subdir_weights.split(','):
                if ':' not in pair:
                    return fail(
                        logger,
                        _("Invalid weight format: {pair}. Expected format: subdir:weight").format(
                            pair=pair
                        ),
                        code=ErrorCode.INVALID_INPUT,
                    )
                subdir, weight_str = pair.split(':', 1)
                subdir = subdir.strip()
                weight = float(weight_str.strip())
                if weight < 0:
                    return fail(
                        logger,
                        _("Weight must be non-negative: {subdir}={weight}").format(
                            subdir=subdir, weight=weight
                        ),
                        code=ErrorCode.INVALID_INPUT,
                    )
                subdir_weights[subdir] = weight
            
            # Validate that weighted subdirectories exist in subdirs
            invalid_weights = set(subdir_weights.keys()) - set(args.subdirs)
            if invalid_weights:
                return fail(
                    logger,
                    _("Subdirectories in weights not found in --subdirs: {weights}").format(
                        weights=invalid_weights
                    ),
                    code=ErrorCode.INVALID_INPUT,
                )
        
        # Parser defaults are None so these come from the config named by --config.
        gd = gather_pipeline_defaults()
        if args.raw_data_dir is None:
            args.raw_data_dir = gd["raw_data_dir"]
        if args.target_dir is None:
            args.target_dir = gd["target_dir"]
        if args.rejected_dir is None:
            args.rejected_dir = gd["rejected_dir"]
        if args.target_count is None:
            args.target_count = gd["target_count"]

        layout = data_class_layout_defaults()
        mt = resolve_model_type_cli(args)
        # Create and run gatherer
        gatherer = ImageGatherer(
            source_dir=str(args.source_dir),
            valid_subdirs=args.subdirs,
            target_dir=Path(args.target_dir),
            target_count=args.target_count,
            rejected_dir=Path(args.rejected_dir) if args.rejected_dir is not None else None,
            subdir_weights=subdir_weights if subdir_weights else None,
            class_qualifying_subdir=layout.get("class_qualifying_subdir"),
            model_type=mt,
        )
        
        # Store raw data directory
        gatherer.raw_data_dir = args.raw_data_dir
        
        success = gatherer.run(cancel_event=job_cancel_event())
        if success:
            show_result(
                {
                    "run_id": gatherer.run_id,
                    "target_dir": gatherer.run_target_dir,
                    "files_copied": gatherer.stats["files_copied"],
                }
            )
        return 0 if success else 1
    except OperationCancelled:
        raise
    except ValueError as e:
        return fail(logger, _("Configuration error: {e}").format(e=e), exc=e)
    except Exception as e:
        return fail(logger, _("Error in data gather: {e}").format(e=e), exc_info=True, exc=e)


def handle_data_convert(args):
    """Handle 'mb data convert' command."""
    # TODO: Pass args.format into ImageConverter (or downstream) when non-JPEG targets are supported.
    # Today ImageConverter is JPEG-oriented; --format is accepted but not yet applied.
    try:
        reload_pipeline_config(getattr(args, "config", None), force=True)
        _fill_data_path_defaults(args)
        mt = resolve_model_type_cli(args)
        converter = ImageConverter(raw_data_dir=args.raw_data_dir, model_type=mt)
        success = converter.run(
            cancel_event=job_cancel_event(),
            skip_space_check=getattr(args, "skip_space_check", False),
            run_id=getattr(args, "run_id", None),
        )
        if success:
            counts = (
                "files_converted",
                "files_copied",
                "files_visual_extracted",
                "files_skipped",
                "files_failed",
            )
            show_result({"run_id": converter.run_id, **{k: converter.stats[k] for k in counts}})
        return 0 if success else 1
    except OperationCancelled:
        raise
    except Exception as e:
        return fail(logger, _("Error in data convert: {e}").format(e=e), exc_info=True, exc=e)


def handle_data_deduplicate(args):
    """Handle 'mb data deduplicate' command."""
    try:
        reload_pipeline_config(getattr(args, "config", None), force=True)
        _fill_data_path_defaults(args)
        deduplicator = ImageDeduplicator(raw_data_dir=args.raw_data_dir)
        success = deduplicator.run(
            cancel_event=job_cancel_event(),
            list_only=bool(getattr(args, "list_only", False)),
            run_id=getattr(args, "run_id", None),
        )
        if success:
            result = dict(deduplicator.stats)
            text = None
            if getattr(args, "list_only", False):
                result["duplicate_groups"] = deduplicator.duplicate_groups
                text = deduplicator.duplicate_groups_as_json()
            show_result(result, text)
        return 0 if success else 1
    except OperationCancelled:
        raise
    except Exception as e:
        return fail(logger, _("Error in data deduplicate: {e}").format(e=e), exc_info=True, exc=e)


def handle_data_upscale(args):
    """Handle 'mb data upscale' command."""
    try:
        reload_pipeline_config(getattr(args, "config", None), force=True)
        _fill_data_path_defaults(args)
        # Determine review directory
        if hasattr(args, 'review_dir') and args.review_dir:
            review_dir = args.review_dir
        else:
            review_dir = args.raw_data_dir / "small_images_review"
        
        upscaler = ImageUpscaler(review_dir=review_dir)
        success = upscaler.run(cancel_event=job_cancel_event())
        if success:
            show_result(
                {
                    "output_dir": upscaler.upscaled_dir,
                    **{k: upscaler.stats[k] for k in ("total_found", "upscaled", "skipped")},
                }
            )
        return 0 if success else 1
    except OperationCancelled:
        raise
    except Exception as e:
        return fail(logger, _("Error in data upscale: {e}").format(e=e), exc_info=True, exc=e)


def handle_data_create_dataset(args):
    """Handle 'mb data create-dataset' command."""
    try:
        reload_pipeline_config(getattr(args, "config", None), force=True)
        _fill_data_path_defaults(args, data_dir=True)
        mt = resolve_model_type_cli(args)

        if mt == ModelType.IMAGE_GENERATION_LORA:
            from mb.data.lora_dataset import LoraDatasetCreator

            creator_lora = LoraDatasetCreator(raw_data_dir=args.raw_data_dir, data_dir=args.data_dir)
            success = creator_lora.run(cancel_event=job_cancel_event())
            if success:
                report = creator_lora.report
                show_result(
                    {
                        "data_dir": report.data_dir,
                        "n_scanned": report.n_scanned,
                        "n_copied": report.n_copied,
                        "n_captioned": report.n_captioned,
                        "n_skipped": report.n_skipped,
                    }
                )
            return 0 if success else 1

        if mt == ModelType.IMAGE_GENERATION:
            return fail(
                logger,
                _("Image generation dataset creation is not implemented yet."),
                code=ErrorCode.NOT_IMPLEMENTED,
            )

        if mt == ModelType.TEXT_CLASSIFICATION:
            return fail(
                logger,
                _(
                    "Text classification datasets are prepared outside mb as a dataset.tsv "
                    "with a fixed split column; check one with `mb text verify`."
                ),
                code=ErrorCode.INVALID_INPUT,
            )

        from mb.utils.storage import check_target_external_storage, check_same_drive
        from mb.data.dataset import confirm_user_action

        ds_opts = resolve_create_dataset_cli(args)

        # Storage checks
        if check_target_external_storage(logger, args.data_dir, override=getattr(args, 'allow_external_storage', False)):
            return fail(
                logger,
                _("Process terminated due to external storage detection."),
                code=ErrorCode.FAILED,
            )
        
        # User confirmation for same drive case
        if check_same_drive(args.raw_data_dir, args.data_dir):
            if not confirm_user_action(logger, args):
                return 1
        
        # Set random seed from CLI or pipeline (resolve_create_dataset_cli)
        if ds_opts["seed"] is not None:
            import random

            random.seed(ds_opts["seed"])
            logger.info(_("Using random seed: %s"), ds_opts["seed"])

        creator = DatasetCreator(
            raw_data_dir=args.raw_data_dir,
            data_dir=args.data_dir,
            test_per_class=ds_opts["test_per_class"],
            balance_train=getattr(args, 'balance_train', False),
            max_train_per_class=getattr(args, 'max_train_per_class', None),
            run_id=getattr(args, 'run_id', None),
            skip_space_check=getattr(args, "skip_space_check", False),
            test_split_mode=ds_opts["test_split_mode"],
            test_small_class_threshold=ds_opts["test_small_class_threshold"],
            reset_snapshot_stages=getattr(args, "reset_snapshot_stages", False),
        )
        
        success = creator.run(cancel_event=job_cancel_event())
        if success:
            show_result(
                {
                    "data_dir": args.data_dir,
                    "train_counts": creator.stats["final_train_counts"],
                    "test_counts": creator.stats["final_test_counts"],
                }
            )
        return 0 if success else 1
    except OperationCancelled:
        raise
    except Exception as e:
        return fail(
            logger,
            _("Error in data create-dataset: {e}").format(e=e),
            exc=e,
            exc_info=True,
        )


def handle_data_fix_jpeg_extension_mismatch(args):
    """Handle ``mb data fix-jpeg-extension-mismatch``."""
    import random

    try:
        reload_pipeline_config(getattr(args, "config", None), force=True)
        from mb.data.find_jpeg_extension_mismatches import repair_mislabeled_jpeg_extensions

        raw_data_dir = resolve_fix_jpeg_raw_data_dir_cli(args)

        dry_run = bool(getattr(args, "dry_run", False))
        report_json = bool(getattr(args, "report_json", False))
        report_pillow = bool(getattr(args, "report_pillow", False))
        report_quiet = bool(getattr(args, "report_quiet", False))
        if (report_pillow or report_quiet) and not dry_run:
            return fail(
                logger,
                _("--pillow and --quiet require --dry-run"),
                code=ErrorCode.INVALID_INPUT,
            )
        if report_pillow and not report_json:
            return fail(logger, _("--pillow requires --json"), code=ErrorCode.INVALID_INPUT)

        mt = resolve_model_type_cli(args)
        seed = getattr(args, "seed", None)
        rng = random.Random(seed) if seed is not None else None
        ok, stats = repair_mislabeled_jpeg_extensions(
            raw_data_dir,
            model_type=mt,
            dry_run=dry_run,
            json_lines=report_json,
            dry_run_pillow=report_pillow,
            dry_run_quiet=report_quiet,
            json_lines_to_logger=False,
            include_static_format_mismatches=bool(
                getattr(args, "include_static_format_mismatches", False)
            ),
            verbose=bool(getattr(args, "fix_jpeg_verbose", False)),
            rng=rng,
        )
        if not ok:
            return 1
        if dry_run and stats.actionable_mismatches_found > 0:
            return 1
        return 0
    except Exception as e:
        return fail(
            logger,
            _("Error in data fix-jpeg-extension-mismatch: {e}").format(e=e),
            exc=e,
            exc_info=True,
        )


def handle_data_estimate_space(args):
    """Handle ``mb data estimate-space``."""
    try:
        reload_pipeline_config(getattr(args, "config", None), force=True)
        _fill_data_path_defaults(args)
        mt = resolve_model_type_cli(args)
        if args.operation == ModelBuildStepCommand.CONVERT.value:
            from mb.space_estimate import run_convert_estimate

            report = run_convert_estimate(args.raw_data_dir, mt)
            show_result(report.to_dict(), report.message)
            logger.info(report.message)
            return 0 if report.ok else 2
        if args.data_dir is None:
            return fail(
                logger,
                _("--data-dir is required when operation is create-dataset"),
                code=ErrorCode.INVALID_INPUT,
            )
        from mb.space_estimate import run_create_dataset_estimate

        report = run_create_dataset_estimate(args.raw_data_dir, args.data_dir)
        show_result(report.to_dict(), report.message)
        logger.info(report.message)
        return 0 if report.ok else 2
    except Exception as e:
        return fail(
            logger, _("Error in data estimate-space: {e}").format(e=e), exc=e, exc_info=True
        )


def handle_train(args):
    """Handle 'mb train' command."""
    try:
        from mb.training.trainer import ModelTrainer

        # Pipeline YAML (--config) for model/data/training/paths defaults
        reload_pipeline_config(getattr(args, "config", None), force=True)
        pipeline = get_pipeline_config()

        # TODO: Read an RNG seed from pipeline config (e.g. a dedicated ``training.seed`` or
        # ``model.seed``; align whether ``data.seed`` should apply here too) and set
        # ``random`` / ``numpy`` / ``torch`` (and CUDA deterministic flags as needed) before
        # ``ModelTrainer.train`` so runs are reproducible. Wire the same hook for the
        # ``train_args_json`` branch below.

        if getattr(args, "train_args_json", None):
            run_args = load_training_run_args_json(args.train_args_json)
            mt_cfg = ModelType.from_pipeline_value(pipeline.get("model.default_type"))
            if mt_cfg == ModelType.IMAGE_GENERATION:
                return fail(
                    logger,
                    _("Image generation training is not implemented yet."),
                    code=ErrorCode.NOT_IMPLEMENTED,
                )
            if mt_cfg == ModelType.IMAGE_GENERATION_LORA:
                return fail(
                    logger,
                    _("Image generation LoRA training is not implemented yet."),
                    code=ErrorCode.NOT_IMPLEMENTED,
                )
            if mt_cfg != ModelType.IMAGE_CLASSIFICATION:
                return fail(
                    logger,
                    _("Unsupported model type from config: {t}").format(t=mt_cfg.value),
                    code=ErrorCode.INVALID_INPUT,
                )
            model_type = ModelType.IMAGE_CLASSIFICATION
            data_dir = run_args.data_dir
            if not data_dir.exists():
                return fail(
                    logger,
                    _("Data directory does not exist: {path}").format(path=data_dir),
                    code=ErrorCode.NOT_FOUND,
                )
            output_dir = run_args.output_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            trainer = ModelTrainer(
                framework=run_args.framework,
                model_type=model_type,
                pipeline_config=pipeline,
            )
            supported_archs = trainer.get_supported_architectures()
            if run_args.architecture.value not in supported_archs:
                fail(
                    logger,
                    _("Architecture '{arch}' not supported for framework '{fw}'").format(
                        arch=run_args.architecture.value, fw=run_args.framework.value
                    ),
                    code=ErrorCode.INVALID_INPUT,
                )
                logger.info(
                    _(
                        "Supported architectures: {supported_archs}"
                    ).format(supported_archs=supported_archs))
                return 1
            logger.info(
                _(
                    "Starting training from JSON ({framework}/{architecture})"
                ).format(framework=run_args.framework.value, architecture=run_args.architecture.value)
            )
            model_path = trainer.train(
                run_args, cancel_event=job_cancel_event(), progress_cb=job_progress()
            )
            logger.info(
                _("Training completed successfully. Model saved to: {path}").format(path=model_path)
            )
            show_result({"model_path": model_path})
            return 0
        
        # Determine framework
        framework_raw = args.framework or pipeline.get("model.default_framework", FrameworkType.get_default().value)
        fw = FrameworkType.try_from(framework_raw)
        if fw is None:
            return fail(
                logger,
                _("Unsupported framework: {fw}").format(fw=framework_raw),
                code=ErrorCode.INVALID_INPUT,
            )
        # Determine model type
        mt = ModelType.from_pipeline_value(args.model_type or pipeline.get("model.default_type"))
        if mt == ModelType.IMAGE_GENERATION:
            return fail(
                logger,
                _("Image generation training is not implemented yet."),
                code=ErrorCode.NOT_IMPLEMENTED,
            )
        if mt == ModelType.IMAGE_GENERATION_LORA:
            from mb.training.lora_diffusion_trainer import run_train_image_generation_lora_cli

            return run_train_image_generation_lora_cli(args, pipeline)
        if mt == ModelType.TEXT_CLASSIFICATION:
            from mb.training.text_trainer import run_train_text_classification_cli

            return run_train_text_classification_cli(args, pipeline)
        if mt != ModelType.IMAGE_CLASSIFICATION:
            return fail(
                logger,
                _("Unsupported model type: {t}").format(t=mt.value),
                code=ErrorCode.INVALID_INPUT,
            )
        model_type = mt

        # Determine architecture
        arch_raw = args.architecture or pipeline.get("model.default_architecture", ArchitectureType.get_default().value)
        arch = ArchitectureType.try_from(arch_raw)
        if arch is None:
            return fail(
                logger,
                _("Unsupported architecture: {arch}").format(arch=arch_raw),
                code=ErrorCode.INVALID_INPUT,
            )
        
        # Determine data directory
        data_dir = args.data_dir or pipeline.path('data.data_dir', 'data')
        if not data_dir.exists():
            return fail(
                logger,
                _("Data directory does not exist: {path}").format(path=data_dir),
                code=ErrorCode.NOT_FOUND,
            )
        
        # Determine output directory
        output_dir = args.output_dir or pipeline.path('paths.models_dir', 'data/models')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare CLI hyperparameters
        cli_hyperparams = {}
        if args.frozen_epochs is not None:
            cli_hyperparams['frozen_epochs'] = args.frozen_epochs
        if args.unfrozen_epochs is not None:
            cli_hyperparams['unfrozen_epochs'] = args.unfrozen_epochs
        if args.frozen_lr is not None:
            cli_hyperparams['frozen_lr'] = args.frozen_lr
        if args.unfrozen_lr_max is not None:
            cli_hyperparams['unfrozen_lr_max'] = args.unfrozen_lr_max
        if args.unfrozen_lr_min is not None:
            cli_hyperparams['unfrozen_lr_min'] = args.unfrozen_lr_min
        if args.batch_size is not None:
            cli_hyperparams['batch_size'] = args.batch_size
        if args.image_size is not None:
            cli_hyperparams['image_size'] = args.image_size
        if args.num_workers is not None:
            cli_hyperparams['num_workers'] = args.num_workers
        if getattr(args, 'allow_resolution_mismatch', False):
            cli_hyperparams['allow_resolution_mismatch'] = True
        if getattr(args, 'class_weighting', None) is not None:
            cli_hyperparams['class_weighting'] = args.class_weighting
        if getattr(args, 'class_weight_max', None) is not None:
            cli_hyperparams['class_weight_max'] = args.class_weight_max
        for key in (
            'optimizer',
            'weight_decay',
            'layer_decay',
            'grad_accum_steps',
            'mixed_precision',
            'gradient_checkpointing',
            'restore_best',
        ):
            if getattr(args, key, None) is not None:
                cli_hyperparams[key] = getattr(args, key)

        # Create trainer
        trainer = ModelTrainer(
            framework=fw,
            model_type=model_type,
            pipeline_config=pipeline,
        )

        # Check if architecture is supported
        supported_archs = trainer.get_supported_architectures()
        if arch.value not in supported_archs:
            fail(
                logger,
                _("Architecture '{arch}' not supported for framework '{fw}'").format(
                    arch=arch.value, fw=fw.value
                ),
                code=ErrorCode.INVALID_INPUT,
            )
            logger.info(
                _(
                    "Supported architectures: {supported_archs}"
                ).format(supported_archs=supported_archs))
            return 1

        # Train model
        logger.info(_("Starting training with {framework}/{architecture}").format(framework=fw.value, architecture=arch.value))
        run_args = TrainingRunArgs(
            framework=fw,
            architecture=arch,
            data_dir=data_dir,
            output_dir=output_dir,
            resume_from=args.resume_from,
            run_id=getattr(args, "run_id", None),
            update_snapshot=not getattr(args, "skip_snapshot_update", False),
            cli_hyperparams=dict(cli_hyperparams),
            label_mode=(
                LabelMode.try_from(getattr(args, "label_mode", None))
                or LabelMode.try_from(pipeline.get("data.label_mode"))
                or LabelMode.get_default()
            ),
        )
        model_path = trainer.train(
            run_args, cancel_event=job_cancel_event(), progress_cb=job_progress()
        )
        
        logger.info(
            _("Training completed successfully. Model saved to: {path}").format(path=model_path)
        )
        show_result({"model_path": model_path})
        return 0
        
    except OperationCancelled:
        raise
    except Exception as e:
        return fail(logger, _("Training failed: {err}").format(err=e), exc_info=args.verbose, exc=e)


def handle_convert(args):
    """Handle 'mb convert' command."""
    try:
        from mb.conversion.converters import convert_model
        
        # Validate arguments
        if not args.input.exists():
            return fail(
                logger,
                _("Input model file not found: {path}").format(path=args.input),
                code=ErrorCode.NOT_FOUND,
            )

        from mb.models.generation_architectures import looks_like_lora_adapter

        if looks_like_lora_adapter(args.input):
            return fail(
                logger,
                _(
                    "{path} looks like a LoRA adapter (from `mb train --model-type "
                    "image_generation_lora`), not a full model checkpoint — `mb convert` "
                    "doesn't apply to it. It's already a portable safetensors artifact, "
                    "usable directly (e.g. a diffusers pipeline's load_lora_weights())."
                ).format(path=args.input),
                code=ErrorCode.INVALID_INPUT,
            )

        # Check if architecture/num_classes are needed
        source_framework = args.framework
        if source_framework is None:
            from mb.conversion.converters import detect_model_framework
            source_framework = detect_model_framework(args.input)
            if source_framework is None:
                return fail(
                    logger,
                    _("Could not detect source framework. Please specify --framework"),
                    code=ErrorCode.INVALID_INPUT,
                )
        
        if source_framework == FrameworkType.PYTORCH.value and args.target == ConversionTargetFormat.ONNX.value:
            if args.architecture is None or args.num_classes is None:
                return fail(
                    logger,
                    _("PyTorch -> ONNX conversion requires --architecture and --num-classes"),
                    code=ErrorCode.INVALID_INPUT,
                )
        
        # Perform conversion
        logger.info(
            _(
                "Converting {input} ({source_framework}) -> {output} ({target})"
            ).format(
                input=args.input,
                source_framework=source_framework,
                output=args.output,
                target=args.target,
            ))
        
        success = convert_model(
            input_path=args.input,
            output_path=args.output,
            source_framework=source_framework,
            target_format=args.target,
            architecture=args.architecture,
            num_classes=args.num_classes,
            image_size=args.image_size,
            class_names=getattr(args, 'class_names', None),
            cancel_event=job_cancel_event(),
        )

        if success:
            logger.info(
                _("Conversion completed successfully: {path}").format(path=args.output)
            )
            written: List[Path] = []
            quantize_modes = getattr(args, 'quantize', None)
            if quantize_modes:
                if args.target != ConversionTargetFormat.ONNX.value:
                    return fail(
                        logger,
                        _("--quantize applies to --target onnx only; skipping quantization."),
                        code=ErrorCode.INVALID_INPUT,
                    )
                from mb.conversion.quantize import quantize_onnx_variants

                written = quantize_onnx_variants(
                    args.output, quantize_modes, cancel_event=job_cancel_event()
                )
                if len(written) != len(quantize_modes):
                    return fail(
                        logger,
                        _("Only {n} of {total} quantized variants were written.").format(
                            n=len(written), total=len(quantize_modes)
                        ),
                        code=ErrorCode.FAILED,
                    )
                for path in written:
                    logger.info(_("Wrote quantized variant: {path}").format(path=path))
            show_result({"output": args.output, "quantized": written})
            return 0
        else:
            return fail(logger, _("Conversion failed"), code=ErrorCode.FAILED)
            
    except OperationCancelled:
        raise
    except Exception as e:
        return fail(
            logger,
            _("Conversion error: {err}").format(err=e),
            exc=e,
            exc_info=args.verbose,
        )


def handle_info_model(args):
    """Handle 'mb info model' command."""
    try:
        info = model_info(args.path)
    except FileNotFoundError as e:
        return fail(logger, _("Model path not found: {path}").format(path=args.path), exc=e)
    except ValueError as e:
        return fail(logger, str(e), exc=e)
    show_result(info, format_model_info(info))
    return 0


def handle_info_dataset(args):
    """Handle 'mb info dataset' command."""
    try:
        info = dataset_info(args.data_dir)
    except FileNotFoundError as e:
        return fail(logger, _("Data directory not found: {path}").format(path=args.data_dir), exc=e)
    except ValueError as e:
        return fail(logger, str(e), exc=e)
    show_result(info, format_dataset_info(info))
    return 0


def handle_export_bundle(args) -> int:
    """Handle 'mb export bundle' command."""
    try:
        from mb.export.bundle import export_bundle

        if not args.input.exists():
            return fail(
                logger,
                _("Input model file not found: {path}").format(path=args.input),
                code=ErrorCode.NOT_FOUND,
            )

        from mb.models.generation_architectures import looks_like_lora_adapter

        if looks_like_lora_adapter(args.input):
            return fail(
                logger,
                _(
                    "{path} looks like a LoRA adapter (from `mb train --model-type "
                    "image_generation_lora`), not a full model checkpoint — `mb export "
                    "bundle` doesn't apply to it. It's already a portable safetensors "
                    "artifact, usable directly (e.g. a diffusers pipeline's "
                    "load_lora_weights())."
                ).format(path=args.input),
                code=ErrorCode.INVALID_INPUT,
            )

        reload_pipeline_config(getattr(args, "config", None), force=True)
        pipeline_config = get_pipeline_config().to_dict()
        if args.no_config_paths:
            data_section = dict(pipeline_config.get("data") or {})
            for key in ("data_dir", "raw_data_dir"):
                data_section.pop(key, None)
            pipeline_config["data"] = data_section

        check_cancel_event(job_cancel_event())
        result = export_bundle(
            input_model=args.input,
            output_dir=args.output_dir,
            architecture=args.architecture,
            num_classes=args.num_classes,
            class_names=list(args.class_names) if args.class_names else None,
            data_dir=args.data_dir,
            image_size=args.image_size,
            include_architecture_py=not bool(args.no_architecture_py),
            pipeline_config=pipeline_config,
            snapshot_path=args.snapshot,
            run_id=args.run_id,
        )
        logger.info(_("Bundle export completed: {path}").format(path=args.output_dir))
        logger.info(_("Weights: {path}").format(path=result["weights_path"]))
        logger.info(_("Manifest: {path}").format(path=result["manifest_path"]))
        if result.get("architecture_path"):
            logger.info(_("Architecture stub: {path}").format(path=result["architecture_path"]))
        show_result(result)
        return 0
    except OperationCancelled:
        raise
    except Exception as e:
        return fail(logger, _("Export failed: {err}").format(err=e), exc_info=args.verbose, exc=e)


def handle_evaluate_metrics(args) -> int:
    """Handle ``mb evaluate metrics``."""
    reload_pipeline_config(getattr(args, "config", None), force=True)
    from mb.evaluate.metrics import run_evaluate_metrics_cli

    return run_evaluate_metrics_cli(args)


def handle_evaluate_misclassified(args) -> int:
    """Handle ``mb evaluate misclassified``."""
    reload_pipeline_config(getattr(args, "config", None), force=True)
    from mb.evaluate.misclassified import run_evaluate_misclassified_cli

    return run_evaluate_misclassified_cli(args)


def handle_evaluate_compare(args) -> int:
    """Handle ``mb evaluate compare``."""
    reload_pipeline_config(getattr(args, "config", None), force=True)
    from mb.evaluate.compare import run_evaluate_compare_cli

    return run_evaluate_compare_cli(args)


def _text_data_dir_default() -> Path:
    from mb.training.text_config import TEXT_CLASSIFICATION_DEFAULTS

    return get_pipeline_config().path(
        "text_classification.data_dir", TEXT_CLASSIFICATION_DEFAULTS["data_dir"]
    )


def handle_text_verify(args) -> int:
    """Handle ``mb text verify``."""
    from mb.data.text_dataset import verify_text_dataset
    from mb.training.text_config import dataset_file_options

    reload_pipeline_config(getattr(args, "config", None), force=True)
    data_dir = args.data_dir or _text_data_dir_default()
    if not data_dir.is_dir():
        return fail(
            logger,
            _("Data directory not found: {path}").format(path=data_dir),
            code=ErrorCode.NOT_FOUND,
        )
    report = verify_text_dataset(
        data_dir, progress=lambda m: logger.info(m), **dataset_file_options(get_pipeline_config())
    )
    show_result(report.to_jsonable(), report.format())
    return 0 if report.ok else 1


def handle_text_evaluate(args) -> int:
    """Handle ``mb text evaluate``."""
    from mb.evaluate.classification.text_evaluation import METRICS_FILE, evaluate_text_run

    try:
        result = evaluate_text_run(
            args.model,
            data_dir=args.data_dir,
            device=args.device,
            cancel_event=job_cancel_event(),
            progress=job_progress(),
        )
    except (FileNotFoundError, ValueError, ImportError) as e:
        return fail(logger, str(e), exc=e)
    gold = result.metrics["test"]["gold"]
    full = result.metrics["test"]["full"]
    metrics_path = result.run_dir / METRICS_FILE
    summary = _("Test gold AP: {g} — full AP: {f} — decision threshold: {t:.4f}").format(
        g="-" if gold.get("ap") is None else f"{gold['ap']:.4f}",
        f="-" if full.get("ap") is None else f"{full['ap']:.4f}",
        t=result.thresholds.decision,
    )
    show_result(
        {
            "run_dir": result.run_dir,
            "metrics_path": metrics_path,
            "metrics": result.metrics,
            "thresholds": result.thresholds.to_json(),
        },
        summary + "\n" + _("Wrote {path}").format(path=metrics_path),
    )
    return 0


def handle_text_score(args) -> int:
    """Handle ``mb text score``."""
    from mb.evaluate.classification.text_evaluation import score_text_file

    if not args.input.is_file():
        return fail(
            logger,
            _("Input file not found: {path}").format(path=args.input),
            code=ErrorCode.NOT_FOUND,
        )
    try:
        result = score_text_file(
            args.model,
            args.input,
            args.output,
            device=args.device,
            cancel_event=job_cancel_event(),
            progress=job_progress(),
        )
    except (FileNotFoundError, ValueError, ImportError) as e:
        return fail(logger, str(e), exc=e)
    logger.info(
        _("Scored {n} lines -> {path}").format(n=result.n_lines, path=result.output)
    )
    show_result(asdict(result))
    return 0


def handle_text_compare(args) -> int:
    """Handle ``mb text compare``."""
    import glob

    from mb.evaluate.classification.text_evaluation import compare_text_runs, format_compare_table

    dirs: List[Path] = []
    for pattern in args.runs:
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
        dirs.extend(Path(m) for m in matches if Path(m).is_dir())
    rows, skipped = compare_text_runs(dirs)
    for d in skipped:
        logger.warning(_("Skipped (no metrics.json): {path}").format(path=d))
    if not rows:
        return fail(
            logger,
            _("No run directories with metrics.json were found."),
            code=ErrorCode.NOT_FOUND,
        )
    show_result(
        {"runs": [asdict(r) for r in rows], "skipped": skipped}, format_compare_table(rows)
    )
    return 0


def handle_mcp(args) -> int:
    """Handle ``mb mcp``."""
    if IS_BUILD:
        return fail(
            logger,
            _("The MCP server is not included in the compiled build; run it from a pip install."),
            code=ErrorCode.NOT_IMPLEMENTED,
        )
    if sys.version_info < (3, 11):
        return fail(
            logger,
            _("The MCP server needs Python 3.11 or newer."),
            code=ErrorCode.MISSING_DEPENDENCY,
        )
    for root in args.roots:
        if not root.is_dir():
            return fail(
                logger, _("Folder not found: {path}").format(path=root), code=ErrorCode.NOT_FOUND
            )
    try:
        from mb.mcp_server.server import serve
    except ImportError as e:
        return fail(
            logger,
            _(
                'The MCP server needs the \'mcp\' extra: pip install -e ".[mcp]". '
                "Underlying error: {err}"
            ).format(err=e),
            exc=e,
        )
    serve(args.roots, args.config, allow_write=args.allow_write)
    return 0


_TEXT_HANDLERS = {
    TextSubcommand.VERIFY: handle_text_verify,
    TextSubcommand.EVALUATE: handle_text_evaluate,
    TextSubcommand.SCORE: handle_text_score,
    TextSubcommand.COMPARE: handle_text_compare,
}


_EVALUATE_HANDLERS = {
    EvaluateSubcommand.METRICS: handle_evaluate_metrics,
    EvaluateSubcommand.MISCLASSIFIED: handle_evaluate_misclassified,
    EvaluateSubcommand.COMPARE: handle_evaluate_compare,
}


def _run_command(parsed_args) -> int:
    """Dispatch to the handler of the parsed command and return its exit code."""
    if parsed_args.command == ModelBuilderTaskType.DATA.value:
        raw_cmd = parsed_args.data_command
        if not raw_cmd:
            logger.error(_("No data subcommand specified"))
            return 1
        try:
            step = ModelBuildStepCommand(raw_cmd)
        except ValueError:
            logger.error(_("Unknown data subcommand: {cmd}").format(cmd=raw_cmd))
            return 1
        _data_handlers = {
            ModelBuildStepCommand.GATHER: handle_data_gather,
            ModelBuildStepCommand.CONVERT: handle_data_convert,
            ModelBuildStepCommand.DEDUPLICATE: handle_data_deduplicate,
            ModelBuildStepCommand.UPSCALE: handle_data_upscale,
            ModelBuildStepCommand.CREATE_DATASET: handle_data_create_dataset,
            ModelBuildStepCommand.ESTIMATE_SPACE: handle_data_estimate_space,
            ModelBuildStepCommand.FIX_JPEG_EXTENSION_MISMATCH: handle_data_fix_jpeg_extension_mismatch,
        }
        return _data_handlers[step](parsed_args)
    
    elif parsed_args.command == ModelBuilderTaskType.TRAIN.value:
        return handle_train(parsed_args)
    
    elif parsed_args.command == ModelBuilderTaskType.CONVERT.value:
        return handle_convert(parsed_args)
    
    elif parsed_args.command == ModelBuilderTaskType.INFO.value:
        raw_info = parsed_args.info_command
        if not raw_info:
            logger.error(_("No info subcommand specified"))
            return 1
        info_sub = InfoSubcommand.try_from(raw_info)
        if info_sub is None:
            logger.error(_("Unknown info subcommand: {cmd}").format(cmd=raw_info))
            return 1
        if info_sub == InfoSubcommand.MODEL:
            return handle_info_model(parsed_args)
        return handle_info_dataset(parsed_args)

    elif parsed_args.command == ModelBuilderTaskType.EXPORT.value:
        raw_export = parsed_args.export_command
        if not raw_export:
            logger.error(_("No export subcommand specified"))
            return 1
        sub = ExportSubcommand.try_from(raw_export)
        if sub is None:
            logger.error(_("Unknown export subcommand: {cmd}").format(cmd=raw_export))
            return 1
        if sub == ExportSubcommand.BUNDLE:
            return handle_export_bundle(parsed_args)
        logger.error(_("Unhandled export subcommand: {cmd}").format(cmd=sub.value))
        return 1

    elif parsed_args.command == ModelBuilderTaskType.EVALUATE.value:
        raw_ev = parsed_args.evaluate_command
        if not raw_ev:
            logger.error(_("No evaluate subcommand specified"))
            return 1
        ev_sub = EvaluateSubcommand.try_from(raw_ev)
        if ev_sub is None:
            logger.error(_("Unknown evaluate subcommand: {cmd}").format(cmd=raw_ev))
            return 1
        return _EVALUATE_HANDLERS[ev_sub](parsed_args)

    elif parsed_args.command == ModelBuilderTaskType.TEXT.value:
        raw_text = parsed_args.text_command
        if not raw_text:
            logger.error(_("No text subcommand specified"))
            return 1
        text_sub = TextSubcommand.try_from(raw_text)
        if text_sub is None:
            logger.error(_("Unknown text subcommand: {cmd}").format(cmd=raw_text))
            return 1
        return _TEXT_HANDLERS[text_sub](parsed_args)

    elif parsed_args.command == MCP_COMMAND:
        return handle_mcp(parsed_args)

    else:
        logger.error(_("Unknown command: {cmd}").format(cmd=parsed_args.command))
        return 1


def main(args: Optional[list] = None) -> int:
    """
    Main entry point for the CLI.
    
    Args:
        args: Optional list of command-line arguments (defaults to sys.argv)
        
    Returns:
        Exit code (0 for success, non-zero for error)
    """
    parser = create_parser()
    parsed_args = parser.parse_args(args)
    as_json = getattr(parsed_args, "json_output", False)
    job_dir = getattr(parsed_args, "job_dir", None)
    if not as_json and job_dir is None:
        return _execute(parser, parsed_args)

    subcommand = getattr(parsed_args, f"{parsed_args.command}_command", None)
    command = " ".join(filter(None, (parsed_args.command, subcommand)))
    with capture_command_output(json_stdout=as_json) as output:
        if job_dir is None:
            exit_code = _execute(parser, parsed_args)
        else:
            exit_code = _execute_in_job_dir(parser, parsed_args, job_dir, output, command)
    if as_json:
        print(output.to_json(command, exit_code))
    return exit_code


def _execute_in_job_dir(
    parser: argparse.ArgumentParser,
    parsed_args,
    job_dir: Path,
    output: CommandOutput,
    command: str,
) -> int:
    """Run the parsed command, reporting to *job_dir*. A folder of an earlier run is refused."""
    job = JobDir(job_dir)
    try:
        job.open()
    except OSError as e:
        return fail(logger, _("Cannot use job folder {path}: {err}").format(path=job_dir, err=e))
    try:
        exit_code = _execute(parser, parsed_args)
    finally:
        job.close()
    try:
        job.write_result(output.to_json(command, exit_code))
    except OSError as e:
        fail(logger, _("Could not write the result to {path}: {err}").format(path=job_dir, err=e))
        return exit_code or 1
    return exit_code


def _execute(parser: argparse.ArgumentParser, parsed_args) -> int:
    """Set up logging, run the parsed command and turn exceptions into exit codes."""
    log_level = logging.DEBUG if parsed_args.verbose else logging.INFO
    setup_logging(script_name="mb", log_level=log_level)

    # An explicitly named config that is missing would otherwise fall back to the packaged
    # defaults with only a warning, and the command would run with settings the user never chose.
    config_path = getattr(parsed_args, "config", None)
    if config_path is not None and not config_path.is_file():
        return fail(
            logger,
            _("Config file not found: {path} (relative paths resolve from {cwd})").format(
                path=config_path, cwd=Path.cwd()
            ),
            code=ErrorCode.NOT_FOUND,
        )

    # Handle commands
    if not parsed_args.command:
        parser.print_help()
        return 1

    keep_awake = parsed_args.command in _KEEP_AWAKE_COMMANDS
    try:
        if keep_awake:
            sleep_prevention.acquire_wake(sleep_prevention.WakeLevel.SYSTEM)
        with unsafe_torch_loading(getattr(parsed_args, "allow_unsafe_load", False)):
            check_cancel_event(job_cancel_event())
            return _run_command(parsed_args)
    except (KeyboardInterrupt, OperationCancelled):
        message = _("Interrupted by user")
        logger.info(message)
        record_error(message, ErrorCode.CANCELLED)
        return 130
    except Exception as e:
        return fail(logger, _("Error: {err}").format(err=e), exc=e, exc_info=parsed_args.verbose)
    finally:
        if keep_awake:
            sleep_prevention.release_wake(sleep_prevention.WakeLevel.SYSTEM)


def run_data_subcommand_cli(subcommand: str, argv: Optional[List[str]] = None) -> int:
    """
    Run ``mb data <subcommand>`` for ``python -m mb.data.<module>`` entry points.

    *subcommand* must match a :class:`~mb.models.types.ModelBuildStepCommand` ``.value``
    (for example :attr:`~mb.models.types.ModelBuildStepCommand.GATHER`). *argv* defaults to ``sys.argv[1:]``.
    """
    if argv is None:
        argv = sys.argv[1:]
    return main([ModelBuilderTaskType.DATA.value, subcommand, *argv])


if __name__ == "__main__":
    sys.exit(main())
