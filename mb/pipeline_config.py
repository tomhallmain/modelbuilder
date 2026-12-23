"""
Pipeline (ML job) configuration: model, data, training, paths.

This is separate from the desktop shell settings in ``utils.config`` (``gui`` /
``app``). Use :func:`get_pipeline_config` / :func:`reload_pipeline_config` for
``mb train``, :class:`~mb.training.trainer.ModelTrainer`, and training UI.

Default file: ``mb/config/default_pipeline.yaml`` (shipped with the package).

**Data pipeline order** (image classification): **gather** → **convert** →
**create-dataset**. Defaults under ``data.gather`` apply to
:mod:`mb.data.gather` / ``mb data gather``; raw layout and class layout also use
``data.*`` (see :func:`gather_pipeline_defaults`).

**Relative paths** (``data.raw_data_dir``, ``data.data_dir``, ``paths.models_dir``,
``text_classification.data_dir`` / ``runs_dir``) resolve against
:meth:`PipelineConfig.base_dir` (see :func:`pipeline_base_dir`), not the process cwd:
an executable's cwd depends on how it was started. Read them through
:meth:`PipelineConfig.path` / :meth:`PipelineConfig.resolve_path`; ``get`` returns the
stored value, which is what gets saved back to YAML.

After merge, :meth:`PipelineConfig._coerce_data_values` normalizes ``data.*`` types so a
hand-edited YAML cannot break CLI commands. :func:`resolve_data_cli` merges an argparse
``args`` namespace with the active pipeline config, field by field, for the ``mb data *``
subcommands (see :func:`resolve_create_dataset_cli`, :func:`resolve_model_type_cli`,
:func:`resolve_fix_jpeg_raw_data_dir_cli` built on it).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import yaml

from mb.models.types import (
    ArchitectureType,
    ClassWeightingMode,
    FrameworkType,
    LabelMode,
    MixedPrecisionMode,
    ModelType,
    OptimizerType,
)
from mb.utils.constants import DatasetSplitMode
from mb.training.text_config import PIPELINE_SECTION as TEXT_PIPELINE_SECTION
from mb.training.text_config import TEXT_CLASSIFICATION_DEFAULTS
from mb.utils.app_paths import default_work_dir, resource_path
from mb.utils.logging_setup import get_app_data_dir, get_logger
from mb.utils.translations import _

logger = get_logger("mb.pipeline_config")

DEFAULT_PIPELINE_YAML = resource_path("mb", "config", "default_pipeline.yaml")

# The GUI's workspace root (File -> Set workspace folder), or None. Set by the GUI.
_workspace_root: Optional[Path] = None


def set_workspace_root(root: Optional[Path]) -> None:
    """Record the GUI workspace root that :func:`pipeline_base_dir` prefers."""
    global _workspace_root
    _workspace_root = Path(root) if root else None


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(Path(path).expanduser()))


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_app_owned_config(path: Path) -> bool:
    """The packaged defaults, or a file in the app data dir (the GUI's saved pipeline.yaml)."""
    p = _absolute(path)
    return p == _absolute(DEFAULT_PIPELINE_YAML) or _is_within(p, _absolute(get_app_data_dir()))


def pipeline_base_dir(active_path: Optional[Path]) -> Path:
    """Directory that relative paths in the pipeline config loaded from *active_path* resolve against.

    - a user YAML inside the GUI workspace (``<root>/configs/pipeline.yaml``): the workspace root
    - any other user YAML: the folder holding it
    - packaged defaults or the app data dir's pipeline.yaml: the GUI workspace root if set,
      else :func:`~mb.utils.app_paths.default_work_dir`. The app data dir holds app state
      and is no place for datasets.
    """
    root = _absolute(_workspace_root) if _workspace_root is not None else None
    if active_path is not None and not _is_app_owned_config(active_path):
        p = _absolute(active_path)
        if root is not None and _is_within(p, root):
            return root
        return p.parent
    return root if root is not None else _absolute(default_work_dir())


def pipeline_path(pipeline: Any, value: Any) -> Path:
    """*value* resolved by *pipeline*'s :meth:`PipelineConfig.resolve_path`, or as a plain
    ``Path`` for stand-ins (tests) that only implement ``get``."""
    resolve = getattr(pipeline, "resolve_path", None)
    return resolve(value) if resolve is not None else Path(str(value).strip())

_PIPELINE_KEYS = frozenset({"model", "data", "training", "paths", TEXT_PIPELINE_SECTION})
PIPELINE_ROOT_KEYS = _PIPELINE_KEYS

_global_pipeline: Optional["PipelineConfig"] = None


def resolve_gather_path_under_raw(raw_data_dir_str: str, configured: str, fallback: str) -> Path:
    """
    Resolve ``data.gather.default_target_dir`` / ``default_rejected_dir`` to a :class:`~pathlib.Path`.

    Absolute *configured* values are returned unchanged. Otherwise the path is taken as
    relative to ``data.raw_data_dir`` (not the process cwd). Legacy YAML often stored
    ``raw_data/coherent``; when the first path segment matches ``raw_data_dir``'s
    basename, that segment is not duplicated under the raw root.
    """
    raw = Path((raw_data_dir_str or "").strip() or "raw_data")
    s = (configured or "").strip() or fallback
    p = Path(s.replace("\\", "/"))
    if p.is_absolute():
        return p
    parts = p.parts
    if len(parts) >= 2 and parts[0] == raw.name:
        return raw.joinpath(*parts[1:])
    return raw / p


def gather_subpath_for_display(raw_data_dir: str, stored: str) -> str:
    """Shorten legacy ``<raw_basename>/…`` values for pipeline UI display."""
    s = (stored or "").strip()
    if not s:
        return ""
    p = Path(s.replace("\\", "/"))
    if p.is_absolute():
        return s
    raw_name = Path((raw_data_dir or "raw_data").strip() or "raw_data").name
    parts = p.parts
    if len(parts) >= 2 and parts[0] == raw_name:
        return str(Path(*parts[1:]).as_posix())
    return str(p.as_posix())


def gather_subpath_for_storage(raw_data_dir: str, user_input: str, fallback: str) -> str:
    """Normalize gather path fields for YAML: relative segments under ``raw_data_dir``, no duplicated prefix."""
    raw_name = Path((raw_data_dir or "raw_data").strip() or "raw_data").name
    s = (user_input or "").strip()
    if not s:
        return fallback
    p = Path(s.replace("\\", "/"))
    if p.is_absolute():
        return p.as_posix()
    parts = p.parts
    if len(parts) >= 2 and parts[0] == raw_name:
        return str(Path(*parts[1:]).as_posix())
    return str(p.as_posix())


class PipelineConfig:
    """YAML-backed pipeline defaults merged over built-in defaults."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self._active_path: Optional[Path] = None
        self._defaults = self._get_defaults()
        self._config: Dict[str, Any] = self._deep_merge({}, self._defaults)

        if config_path and config_path.exists():
            self.load_from_file(config_path)
        elif config_path:
            logger.warning(_("Pipeline config file not found: %s, using defaults"), config_path)

        self._coerce_data_values()

    def _coerce_data_values(self) -> None:
        """
        Normalize ``data`` subtree types after YAML merge so hand-edited configs stay usable.

        Unknown or invalid values fall back to built-in defaults with a log line.
        """
        defs = self._defaults.get("data") or {}
        raw = self._config.get("data")
        if not isinstance(raw, dict):
            self._config["data"] = dict(defs)
            raw = self._config["data"]

        def _fallback(key: str) -> Any:
            return defs.get(key)

        # test_per_class (anchor for weighted mode and fixed-mode count)
        tp = raw.get("test_per_class", _fallback("test_per_class"))
        try:
            raw["test_per_class"] = max(1, int(float(tp)))
        except (TypeError, ValueError):
            logger.warning(_("Invalid data.test_per_class %r; using default %s"), tp, _fallback("test_per_class"))
            raw["test_per_class"] = int(_fallback("test_per_class"))

        # test_split_mode (stored as string for YAML / to_dict)
        tsm = raw.get("test_split_mode", _fallback("test_split_mode"))

        raw["test_split_mode"] = DatasetSplitMode.normalize(
            None if tsm is None else str(tsm).strip() or None
        ).value

        # test_small_class_threshold
        tst = raw.get("test_small_class_threshold", _fallback("test_small_class_threshold"))
        if tst is None or (isinstance(tst, str) and not str(tst).strip()):
            raw["test_small_class_threshold"] = None
        else:
            try:
                raw["test_small_class_threshold"] = max(1, int(float(tst)))
            except (TypeError, ValueError):
                logger.warning(_("Invalid data.test_small_class_threshold %r; using null"), tst)
                raw["test_small_class_threshold"] = None

        # seed (optional int for create-dataset)
        sd = raw.get("seed", _fallback("seed"))
        if sd is None or (isinstance(sd, str) and not str(sd).strip()):
            raw["seed"] = None
        else:
            try:
                raw["seed"] = int(float(sd))
            except (TypeError, ValueError):
                logger.warning(_("Invalid data.seed %r; using null"), sd)
                raw["seed"] = None

        # image_size
        im = raw.get("image_size", _fallback("image_size"))
        try:
            raw["image_size"] = max(1, int(float(im)))
        except (TypeError, ValueError):
            logger.warning(_("Invalid data.image_size %r; using default %s"), im, _fallback("image_size"))
            raw["image_size"] = int(_fallback("image_size"))

        # batch_size: int or None
        bs = raw.get("batch_size", _fallback("batch_size"))
        if bs is None or (isinstance(bs, str) and not str(bs).strip()):
            raw["batch_size"] = None
        else:
            try:
                raw["batch_size"] = max(1, int(float(bs)))
            except (TypeError, ValueError):
                logger.warning(_("Invalid data.batch_size %r; using null"), bs)
                raw["batch_size"] = None

    def _get_defaults(self) -> Dict[str, Any]:
        return {
            "model": {
                "default_type": "image_classification",
                "default_framework": FrameworkType.get_default().value,
                "default_architecture": ArchitectureType.get_default().value,
            },
            "data": {
                "raw_data_dir": "raw_data",
                # Train/test split root after create-dataset (train/, test/); not the same as raw_data_dir.
                "data_dir": "data",
                # Fixed-mode test count per class; also the anchor for dataset_weighted (no separate key).
                "test_per_class": 1000,
                # "fixed" | "dataset_weighted" — see :meth:`DatasetSplitMode.normalize`
                "test_split_mode": DatasetSplitMode.FIXED.value,
                # null = use test_per_class as the small/large class cutoff for dataset_weighted
                "test_small_class_threshold": None,
                # Optional RNG seed for mb data create-dataset (CLI --seed overrides when set).
                "seed": None,
                "image_size": 224,
                "batch_size": None,
                "image_types": [
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".tif",
                    ".tiff",
                    ".webp",
                    ".bmp",
                    ".gif",
                    ".heic",
                    ".avif",
                ],
                "video_types": [".mp4", ".mkv", ".avi", ".wmv", ".mov", ".flv"],
                # "single_label" | "multi_label" — multi_label reads label_schema.json and
                # labels.jsonl under data_dir (see mb.data.label_schema).
                "label_mode": LabelMode.get_default().value,
                # null = discover class folders under raw_data_dir; else explicit list (order preserved).
                "class_names": None,
                # null = do not require a nested folder; else e.g. "IMAGES" — class dirs must contain it.
                "class_qualifying_subdir": None,
                # Defaults for mb data gather / ImageGatherer (see gather_pipeline_defaults).
                # Raw root is data.raw_data_dir only (no duplicate under gather).
                "gather": {
                    "default_target_count": 100000,
                    "default_target_dir": "coherent",
                    "default_rejected_dir": "rejected",
                },
            },
            "training": {
                "frozen_epochs": 5,
                "unfrozen_epochs": 20,
                "frozen_lr": 0.001,
                "unfrozen_lr_max": 0.0003,
                "unfrozen_lr_min": 0.00001,
                "num_workers": 12,
                # True keeps every epoch's checkpoint; False keeps only the latest.
                "store_checkpoints": False,
                # "none" | "inverse_frequency" | "logit_adjustment" — see
                # mb.training.class_weights
                "class_weighting": ClassWeightingMode.get_default().value,
                # Ceiling on any single class weight (inverse_frequency only).
                "class_weight_max": 50.0,
                # PyTorch image classification only. Defaults reproduce plain Adam, fp32, one
                # learning rate, and keeping the final epoch's weights.
                "optimizer": OptimizerType.get_default().value,
                "weight_decay": 0.0,
                "layer_decay": 1.0,
                "grad_accum_steps": 1,
                "mixed_precision": MixedPrecisionMode.get_default().value,
                "gradient_checkpointing": False,
                "restore_best": False,
            },
            "paths": {
                "models_dir": "data/models",
                "logs_dir": "logs",
            },
            # Validated strictly when used (see mb.training.text_config), not coerced here.
            TEXT_PIPELINE_SECTION: copy.deepcopy(TEXT_CLASSIFICATION_DEFAULTS),
        }

    def load_from_file(self, config_path: Path) -> None:
        try:
            with open(config_path, encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            filtered = {k: v for k, v in raw.items() if k in _PIPELINE_KEYS}
            self._config = self._deep_merge(self._deep_merge({}, self._defaults), filtered)
            self._active_path = config_path
            logger.info(_("Loaded pipeline configuration from %s"), config_path)
        except Exception:
            logger.exception(_("Failed to load pipeline config from %s"), config_path)
            self._config = self._deep_merge({}, self._defaults)
            self._active_path = None

    def _deep_merge(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(base)
        for key, value in override.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def get(self, key_path: str, default: Any = None) -> Any:
        keys = key_path.split(".")
        value: Any = self._config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._config)

    def training_hyperparams(self) -> Dict[str, Any]:
        """
        Flat hyperparameter keys for :meth:`HyperparameterManager.merge_hyperparams`.

        Pulls training-related values from ``training.*`` plus ``data.image_size`` and
        ``data.batch_size`` (merged into the same dict used by the trainer). Keys
        with value ``None`` are omitted so defaults from the model type can apply.
        """
        raw = {
            "frozen_epochs": self.get("training.frozen_epochs"),
            "unfrozen_epochs": self.get("training.unfrozen_epochs"),
            "frozen_lr": self.get("training.frozen_lr"),
            "unfrozen_lr_max": self.get("training.unfrozen_lr_max"),
            "unfrozen_lr_min": self.get("training.unfrozen_lr_min"),
            "num_workers": self.get("training.num_workers"),
            "store_checkpoints": self.get("training.store_checkpoints"),
            "class_weighting": self.get("training.class_weighting"),
            "class_weight_max": self.get("training.class_weight_max"),
            "optimizer": self.get("training.optimizer"),
            "weight_decay": self.get("training.weight_decay"),
            "layer_decay": self.get("training.layer_decay"),
            "grad_accum_steps": self.get("training.grad_accum_steps"),
            "mixed_precision": self.get("training.mixed_precision"),
            "gradient_checkpointing": self.get("training.gradient_checkpointing"),
            "restore_best": self.get("training.restore_best"),
            "image_size": self.get("data.image_size"),
            "batch_size": self.get("data.batch_size"),
        }
        return {k: v for k, v in raw.items() if v is not None}

    @property
    def active_path(self) -> Optional[Path]:
        return self._active_path

    @property
    def base_dir(self) -> Path:
        """Directory relative paths in this config resolve against (:func:`pipeline_base_dir`).

        Computed on each call: the GUI may set its workspace root after the config loaded.
        """
        return pipeline_base_dir(self._active_path)

    def resolve_path(self, value: Any) -> Path:
        """*value* as an absolute path: ``~`` expanded, relative paths joined onto :attr:`base_dir`."""
        p = Path(str(value).strip()).expanduser()
        return p if p.is_absolute() else self.base_dir / p

    def path(self, key_path: str, default: str) -> Path:
        """The path stored under *key_path* (or *default* when unset or blank), resolved."""
        v = self.get(key_path)
        if v is None or not str(v).strip():
            v = default
        return self.resolve_path(v)

    @property
    def file_types(self) -> List[str]:
        """Image extensions plus video extensions when using pipeline video types in UI helpers."""
        ft = list(self.get("data.image_types") or [])
        return ft


def _resolve_default_pipeline_path(config_path: Optional[Path]) -> Optional[Path]:
    if config_path is not None:
        return config_path
    if DEFAULT_PIPELINE_YAML.is_file():
        return DEFAULT_PIPELINE_YAML
    return None


def _pipeline_paths_equivalent(a: Optional[Path], b: Optional[Path]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


def reload_pipeline_config(
    config_path: Optional[Path] = None,
    *,
    force: bool = False,
) -> PipelineConfig:
    """Replace the global pipeline config. ``None`` loads packaged defaults when present."""
    global _global_pipeline
    path = _resolve_default_pipeline_path(config_path)
    if (
        not force
        and _global_pipeline is not None
        and _pipeline_paths_equivalent(_global_pipeline.active_path, path)
    ):
        return _global_pipeline
    _global_pipeline = PipelineConfig(path)
    return _global_pipeline


def get_pipeline_config(config_path: Optional[Path] = None) -> PipelineConfig:
    """
    Return the active :class:`PipelineConfig` singleton.

    Same resolution pattern as :func:`utils.config.get_application_config`: an
    explicit ``Path`` always reloads; ``None`` returns the cached instance or
    loads defaults.
    """
    global _global_pipeline
    if config_path is not None:
        reload_pipeline_config(config_path, force=True)
    elif _global_pipeline is None:
        reload_pipeline_config(None)
    assert _global_pipeline is not None
    return _global_pipeline


@dataclass
class CliField:
    """One CLI-argument <-> pipeline-config mapping consumed by :func:`resolve_data_cli`."""

    name: str
    cli_attr: str
    pipeline_key: Optional[str] = None
    pipeline_default: Any = None
    # Overrides pipeline_key/pipeline_default when the pipeline-side value needs more
    # than a plain dotted-key lookup (e.g. :func:`gather_pipeline_defaults`'s fallback
    # chain for a legacy YAML key).
    pipeline_getter: Optional[Callable[[], Any]] = None
    # Runs on whichever value wins (CLI if not None, else the pipeline value); also
    # receives the pipeline value as a fallback for graceful recovery from a bad CLI
    # flag, mirroring how :meth:`PipelineConfig._coerce_data_values` recovers from bad YAML.
    coerce: Callable[[Any, Any], Any] = staticmethod(lambda value, fallback: value)


def resolve_data_cli(args: Any, fields: Sequence[CliField]) -> Dict[str, Any]:
    """
    Merge an argparse ``args`` namespace with the active pipeline config, per :class:`CliField`.

    Shared engine behind the ``mb data *`` CLI-merge helpers (:func:`resolve_create_dataset_cli`,
    :func:`resolve_model_type_cli`, :func:`resolve_fix_jpeg_raw_data_dir_cli`) -- deliberately
    scoped to those subcommands, not a general "any ``mb`` subcommand" resolver. ``train`` /
    ``convert`` / ``export`` / ``evaluate`` have their own enum-validation shapes that don't
    fit this merge pattern.

    Call after :func:`reload_pipeline_config` so the global config matches ``args.config``.
    For each field: the CLI attribute wins when present and not ``None``; otherwise the
    pipeline value is used (via ``pipeline_getter()`` if given, else
    ``pipeline.get(pipeline_key, pipeline_default)``). Both the winning value and the
    pipeline value are run through ``coerce``, so a malformed CLI flag falls back to the
    pipeline's own (already-normalized) value rather than raising.
    """
    pc = get_pipeline_config()
    out: Dict[str, Any] = {}
    for f in fields:
        if f.pipeline_getter is not None:
            pipeline_value = f.pipeline_getter()
        elif f.pipeline_key:
            pipeline_value = pc.get(f.pipeline_key, f.pipeline_default)
        else:
            pipeline_value = f.pipeline_default
        cli_value = getattr(args, f.cli_attr, None)
        value = cli_value if cli_value is not None else pipeline_value
        out[f.name] = f.coerce(value, pipeline_value)
    return out


def _coerce_min1_int(value: Any, fallback: Any) -> int:
    try:
        return max(1, int(float(value)))
    except (TypeError, ValueError):
        return max(1, int(fallback))


def _coerce_optional_min1_int(value: Any, fallback: Any) -> Optional[int]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return max(1, int(float(value)))
    except (TypeError, ValueError):
        return None


def _coerce_optional_int(value: Any, fallback: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _coerce_split_mode(value: Any, fallback: Any) -> DatasetSplitMode:
    return DatasetSplitMode.normalize(None if value is None else str(value).strip() or None)


def resolve_create_dataset_cli(args: Any) -> Dict[str, Any]:
    """
    Merge ``mb data create-dataset`` CLI options with the active pipeline ``data`` section.

    Call after :func:`reload_pipeline_config` so the global config matches ``args.config``.

    ``data.test_per_class`` is both the fixed-mode test count per class and the anchor for
    ``dataset_weighted`` — there is no separate anchor field.

    CLI flags override the pipeline when provided; omitted CLI options use coerced pipeline
    values (see :meth:`PipelineConfig._coerce_data_values`).

    Returns:
        ``test_per_class``, ``test_split_mode`` (``:class:`~mb.utils.constants.DatasetSplitMode``),
        ``test_small_class_threshold``, and ``seed`` (``None`` if unset).
    """
    from mb.data.dataset import DEFAULT_TEST_PER_CLASS

    fields = [
        CliField(
            "test_per_class",
            "test_per_class",
            "data.test_per_class",
            DEFAULT_TEST_PER_CLASS,
            coerce=_coerce_min1_int,
        ),
        CliField("test_split_mode", "test_split_mode", "data.test_split_mode", coerce=_coerce_split_mode),
        CliField(
            "test_small_class_threshold",
            "test_small_class_threshold",
            "data.test_small_class_threshold",
            coerce=_coerce_optional_min1_int,
        ),
        CliField("seed", "seed", "data.seed", coerce=_coerce_optional_int),
    ]
    return resolve_data_cli(args, fields)


def resolve_model_type_cli(args: Any) -> ModelType:
    """
    Merge ``--model-type`` (gather / data convert / fix-jpeg-extension-mismatch / estimate-space)
    with ``model.default_type``. Unset or unrecognized values fall back to image
    classification (see :meth:`ModelType.from_pipeline_value`).
    """
    fields = [
        CliField(
            "model_type",
            "model_type",
            "model.default_type",
            coerce=lambda value, fallback: ModelType.from_pipeline_value(value),
        ),
    ]
    return resolve_data_cli(args, fields)["model_type"]


def resolve_fix_jpeg_raw_data_dir_cli(args: Any) -> Path:
    """``--raw-data-dir`` for ``fix-jpeg-extension-mismatch``, defaulting like gather/convert."""
    fields = [
        CliField(
            "raw_data_dir",
            "raw_data_dir",
            pipeline_getter=lambda: gather_pipeline_defaults()["raw_data_dir"],
            coerce=lambda value, fallback: Path(value),
        ),
    ]
    return resolve_data_cli(args, fields)["raw_data_dir"]


def data_class_layout_defaults() -> Dict[str, Any]:
    """
    ``data.class_names`` and ``data.class_qualifying_subdir`` for discovery / gather validation.
    """
    pc = get_pipeline_config()
    cn = pc.get("data.class_names")
    cq = pc.get("data.class_qualifying_subdir")
    return {
        "class_names": cn if isinstance(cn, list) else None,
        "class_qualifying_subdir": cq if cq is None or isinstance(cq, str) else None,
    }


def gather_pipeline_defaults() -> Dict[str, Any]:
    """
    Defaults for :mod:`mb.data.gather` (``mb data gather``, Data page gather tab).

    ``raw_data_dir`` is resolved like every config path (:meth:`PipelineConfig.resolve_path`);
    relative gather target/rejected paths are resolved under it
    (see :func:`resolve_gather_path_under_raw`), not the process cwd. Legacy YAML may
    still define ``data.gather.default_raw_data_dir``; it is used only if present
    and ``data.raw_data_dir`` is missing or empty after merge.
    """
    pc = get_pipeline_config()
    d = pc.get("data") or {}
    g = d.get("gather") or {}
    raw = d.get("raw_data_dir")
    if raw is None or (isinstance(raw, str) and not str(raw).strip()):
        raw = g.get("default_raw_data_dir") or "raw_data"
    else:
        raw = str(raw).strip()
    raw_str = str(pc.resolve_path(raw))

    def _gather_cfg_str(key: str, default: str) -> str:
        v = g.get(key, default)
        if v is None:
            return default
        s = str(v).strip()
        return s if s else default

    tgt_s = _gather_cfg_str("default_target_dir", "coherent")
    rej_s = _gather_cfg_str("default_rejected_dir", "rejected")
    return {
        "target_count": int(g.get("default_target_count", 100000)),
        "target_dir": resolve_gather_path_under_raw(raw_str, tgt_s, "coherent"),
        "rejected_dir": resolve_gather_path_under_raw(raw_str, rej_s, "rejected"),
        "raw_data_dir": Path(raw_str),
    }


def reset_pipeline_config() -> None:
    global _global_pipeline
    _global_pipeline = None


def default_pipeline_yaml_dict() -> Dict[str, Any]:
    """Contents of the shipped ``default_pipeline.yaml`` (for GUI reset / export)."""
    with open(DEFAULT_PIPELINE_YAML, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return raw if isinstance(raw, dict) else {}


def save_pipeline_yaml(path: Path, pipeline_config: Dict[str, Any]) -> None:
    """
    Persist ``model`` / ``data`` / ``training`` / ``paths`` / ``text_classification``.

    If *path* already exists and contains other top-level YAML keys (e.g. legacy
    combined ``gui`` + pipeline), only the pipeline keys are updated.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    subset = {k: pipeline_config[k] for k in _PIPELINE_KEYS if k in pipeline_config}
    if path.is_file():
        try:
            with open(path, encoding="utf-8") as f:
                existing = yaml.safe_load(f) or {}
        except Exception:
            logger.exception(_("Could not read existing pipeline file %s"), path)
            existing = {}
        if isinstance(existing, dict):
            merged = dict(existing)
            merged.update(subset)
            out = merged
        else:
            out = subset
    else:
        out = subset
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(out, f, default_flow_style=False, sort_keys=False)
    logger.info(_("Saved pipeline configuration to %s"), path)
