"""
Inspect trained model files and ImageFolder-style dataset directories.

Used by ``mb info model`` / ``mb info dataset`` and the desktop Info page so
behavior stays aligned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from mb.conversion.converters import detect_model_framework
from mb.data.file_types import configured_media_suffixes
from mb.models.frameworks.registry import list_architectures
from mb.utils.command_output import ErrorCode, error_code_for
from mb.utils.translations import _


def _count_class_images(class_dir: Path) -> int:
    n = 0
    for ext in configured_media_suffixes():
        n += len(list(class_dir.glob(f"*{ext}")))
    return n


def _tensor_proto_nbytes(tensor) -> int:
    """Byte size of an ONNX TensorProto payload (embedded data only)."""
    if tensor.raw_data:
        return len(tensor.raw_data)
    try:
        from onnx import numpy_helper

        return int(numpy_helper.to_array(tensor).nbytes)
    except Exception:
        return 0


class _DetailsUnavailable(Exception):
    """The file's contents could not be read; the message is meant for the user."""

    def __init__(self, message: str, code: ErrorCode) -> None:
        super().__init__(message)
        self.code = code


def _onnx_details(path: Path) -> Dict[str, Any]:
    try:
        import onnx
        from onnx import TensorProto
    except ImportError as e:
        raise _DetailsUnavailable(
            _("ONNX details unavailable (install onnx: pip install onnx)."), error_code_for(e)
        ) from e

    try:
        # Do not pull external weight files into memory; report them separately.
        model = onnx.load(str(path), load_external_data=False)
    except Exception as e:
        raise _DetailsUnavailable(
            _("Failed to load ONNX: {err}").format(err=e), error_code_for(e)
        ) from e

    initializers = list(model.graph.initializer)
    embedded_bytes = 0
    external_count = 0
    external_locations: Dict[str, int] = {}

    for init in initializers:
        is_external = (
            getattr(init, "data_location", TensorProto.DEFAULT) == TensorProto.EXTERNAL
            or bool(init.external_data)
        )
        if is_external:
            external_count += 1
            location = None
            length = 0
            for entry in init.external_data:
                if entry.key == "location":
                    location = entry.value
                elif entry.key == "length":
                    try:
                        length = int(entry.value)
                    except ValueError:
                        length = 0
            if location:
                external_locations[location] = external_locations.get(location, 0) + length
        else:
            embedded_bytes += _tensor_proto_nbytes(init)

    external_files = []
    for location, declared in sorted(external_locations.items()):
        ext_path = (path.parent / location).resolve()
        exists = ext_path.is_file()
        external_files.append(
            {
                "path": str(ext_path if exists else path.parent / location),
                "exists": exists,
                "size_bytes": ext_path.stat().st_size if exists else None,
                "declared_bytes": declared or None,
            }
        )

    initializer_names = {t.name for t in initializers}
    return {
        "initializer_count": len(initializers),
        "embedded_weight_bytes": embedded_bytes,
        "external_initializer_count": external_count,
        "external_files": external_files,
        "inputs": [i.name for i in model.graph.input if i.name not in initializer_names],
        "outputs": [o.name for o in model.graph.output],
    }


def _format_onnx_details(details: Dict[str, Any]) -> List[str]:
    embedded_bytes = details["embedded_weight_bytes"]
    external_count = details["external_initializer_count"]
    lines = [
        _("ONNX initializers (weight tensors): {n}").format(n=details["initializer_count"]),
        _("Embedded weight bytes: {n:,}").format(n=embedded_bytes),
    ]

    if external_count:
        lines.append(_("External-data initializers: {n}").format(n=external_count))
        for ext in details["external_files"]:
            if ext["exists"]:
                lines.append(
                    _("  External file: {path} ({n:,} bytes)").format(
                        path=ext["path"], n=ext["size_bytes"]
                    )
                )
            else:
                declared = ext["declared_bytes"]
                lines.append(
                    _("  External file {status}: {path} ({detail})").format(
                        status=_("missing"),
                        path=ext["path"],
                        detail=_("{n:,} bytes declared").format(n=declared)
                        if declared
                        else _("size unknown"),
                    )
                )

    if details["inputs"]:
        lines.append(_("Inputs: {names}").format(names=", ".join(details["inputs"])))
    if details["outputs"]:
        lines.append(_("Outputs: {names}").format(names=", ".join(details["outputs"])))

    if not details["initializer_count"] or (embedded_bytes == 0 and external_count == 0):
        lines.append(
            _(
                "Warning: no weight tensors found in this ONNX file "
                "(graph-only or incomplete export)."
            )
        )
    elif embedded_bytes == 0 and any(not ext["exists"] for ext in details["external_files"]):
        lines.append(
            _(
                "Warning: weights are stored in external data files that are missing "
                "next to the ONNX file."
            )
        )

    return lines


def _pytorch_details(path: Path) -> Dict[str, Any]:
    try:
        import torch
    except ImportError as e:
        raise _DetailsUnavailable(
            _("PyTorch details unavailable (install torch)."), error_code_for(e)
        ) from e

    from mb.utils.torch_loading import load_torch_file

    try:
        raw = load_torch_file(path)
    except Exception as e:
        raise _DetailsUnavailable(
            _("Failed to load PyTorch file: {err}").format(err=e), error_code_for(e)
        ) from e

    from mb.evaluate._weights import extract_pytorch_state_dict

    try:
        state_dict = extract_pytorch_state_dict(raw)
    except ValueError as e:
        raise _DetailsUnavailable(str(e), error_code_for(e)) from e

    # A state dict can carry metadata such as an epoch number next to its tensors.
    tensors = [v for v in state_dict.values() if isinstance(v, torch.Tensor)]
    is_checkpoint = isinstance(raw, dict) and "model_state_dict" in raw
    return {
        "tensor_count": len(tensors),
        "parameter_count": sum(int(t.numel()) for t in tensors),
        "weight_bytes": sum(int(t.numel() * t.element_size()) for t in tensors),
        "is_checkpoint": is_checkpoint,
        "other_checkpoint_keys": sorted(str(k) for k in raw if k != "model_state_dict")
        if is_checkpoint
        else [],
    }


def _format_pytorch_details(details: Dict[str, Any]) -> List[str]:
    lines = [
        _("State-dict tensors: {n}").format(n=details["tensor_count"]),
        _("Parameters: {n:,}").format(n=details["parameter_count"]),
        _("Weight bytes: {n:,}").format(n=details["weight_bytes"]),
    ]
    if details["is_checkpoint"]:
        lines.append(_("Checkpoint layout: model_state_dict"))
        extra = details["other_checkpoint_keys"]
        if extra:
            lines.append(_("Other checkpoint keys: {keys}").format(keys=", ".join(extra)))
    return lines


def _safetensors_details(path: Path) -> Dict[str, Any]:
    try:
        from safetensors import safe_open
    except ImportError as e:
        raise _DetailsUnavailable(
            _("SafeTensors details unavailable (install safetensors)."), error_code_for(e)
        ) from e

    try:
        n_tensors = 0
        n_params = 0
        weight_bytes = 0
        with safe_open(str(path), framework="np") as handle:
            for key in handle.keys():
                arr = handle.get_tensor(key)
                n_tensors += 1
                n_params += int(arr.size)
                weight_bytes += int(arr.nbytes)
    except Exception as e:
        raise _DetailsUnavailable(
            _("Failed to load SafeTensors file: {err}").format(err=e), error_code_for(e)
        ) from e

    return {
        "tensor_count": n_tensors,
        "parameter_count": n_params,
        "weight_bytes": weight_bytes,
    }


def _format_safetensors_details(details: Dict[str, Any]) -> List[str]:
    return [
        _("Tensors: {n}").format(n=details["tensor_count"]),
        _("Parameters: {n:,}").format(n=details["parameter_count"]),
        _("Weight bytes: {n:,}").format(n=details["weight_bytes"]),
    ]


# Detected framework -> (reader, text formatter); other frameworks have no details.
_DETAILS = {
    "onnx": (_onnx_details, _format_onnx_details),
    "pytorch": (_pytorch_details, _format_pytorch_details),
    "safetensors": (_safetensors_details, _format_safetensors_details),
}


def model_info(model_path: Path) -> Dict[str, Any]:
    """
    Describe *model_path* as JSON-compatible data.

    ``details`` depends on ``framework`` and is None for a framework without details or when
    the contents could not be read; ``details_error`` then gives the reason, if there is one.

    Ensures framework registration side effects have run so architecture lists are complete.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path is not a regular file.
    """
    resolved = model_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(str(resolved))
    if not resolved.is_file():
        raise ValueError(_("Path is not a file: {path}").format(path=resolved))

    framework = detect_model_framework(resolved)
    details = None
    details_error = None
    if framework in _DETAILS:
        read, _format = _DETAILS[framework]
        try:
            details = read(resolved)
        except _DetailsUnavailable as e:
            details_error = {"code": e.code.value, "message": str(e)}

    try:
        from mb.models.frameworks import pytorch  # noqa: F401
    except Exception:
        pass
    try:
        from mb.models.frameworks import keras  # noqa: F401
    except Exception:
        pass
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "framework": framework,
        "details": details,
        "details_error": details_error,
        "registered_architectures": list_architectures(),
    }


def format_model_info(info: Dict[str, Any]) -> str:
    """Human-readable report for a :func:`model_info` result."""
    framework = info["framework"]
    lines = [
        _("Path: {path}").format(path=info["path"]),
        _("Size: {n:,} bytes").format(n=info["size_bytes"]),
        _("Detected framework/type: {fw}").format(fw=framework or _("unknown")),
        "",
    ]
    if info["details_error"] is not None:
        lines.extend([info["details_error"]["message"], ""])
    elif info["details"] is not None:
        _read, format_details = _DETAILS[framework]
        lines.extend(format_details(info["details"]))
        lines.append("")

    lines.append(_("Registered architectures:"))
    for fw, items in info["registered_architectures"].items():
        lines.append(
            "- {fw}: {names}".format(
                fw=fw,
                names=", ".join(items) if items else _("(none)"),
            )
        )
    return "\n".join(lines)


def model_info_text(model_path: Path) -> str:
    """:func:`model_info` as text; raises the same errors."""
    return format_model_info(model_info(model_path))


def dataset_info(data_dir: Path) -> Dict[str, Any]:
    """
    Per-class image counts of the ``train`` / ``test`` splits under *data_dir*, as
    JSON-compatible data. A split without a folder has ``exists`` False and no classes.

    Raises:
        FileNotFoundError: If *data_dir* does not exist.
        ValueError: If *data_dir* is not a directory.
    """
    resolved = data_dir.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(str(resolved))
    if not resolved.is_dir():
        raise ValueError(_("Path is not a directory: {path}").format(path=resolved))

    splits: Dict[str, Any] = {}
    for split in ("train", "test"):
        split_dir = resolved / split
        exists = split_dir.exists()
        class_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir()) if exists else []
        classes = [{"name": d.name, "count": _count_class_images(d)} for d in class_dirs]
        splits[split] = {
            "exists": exists,
            "classes": classes,
            "total": sum(c["count"] for c in classes),
        }
    return {"data_dir": str(resolved), "splits": splits}


def format_dataset_info(info: Dict[str, Any]) -> str:
    """Human-readable summary for a :func:`dataset_info` result."""
    lines = [_("Data dir: {path}").format(path=info["data_dir"]), ""]
    for split, data in info["splits"].items():
        lines.append(f"[{split}]")
        if data["exists"]:
            lines.extend(f"  {c['name']}: {c['count']}" for c in data["classes"])
            lines.append(_("  total: {n}").format(n=data["total"]))
        else:
            lines.append(_("  missing"))
        lines.append("")
    return "\n".join(lines)


def dataset_info_text(data_dir: Path) -> str:
    """:func:`dataset_info` as text; raises the same errors."""
    return format_dataset_info(dataset_info(data_dir))
