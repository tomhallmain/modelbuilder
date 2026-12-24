"""
Grad-CAM heatmaps for misclassified images (PyTorch ResNets).

Each output file shows the image as the model sees it, then where the model found evidence for
the predicted class and for the folder's class. Both heatmaps share one scale, so their
strengths can be compared within a file but not between files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from mb.evaluate._contracts import ExplainOptions, MisclassifiedSample
from mb.models.types import ArchitectureType, FrameworkType
from mb.utils.logging_setup import get_logger
from mb.utils.translations import _

logger = get_logger(__name__)

SUPPORTED_ARCHITECTURES = tuple(
    a.value
    for a in (
        ArchitectureType.RESNET18,
        ArchitectureType.RESNET34,
        ArchitectureType.RESNET50,
        ArchitectureType.RESNET101,
        ArchitectureType.RESNET152,
    )
)

_CAPTION_HEIGHT = 16
_MAX_OVERLAY_ALPHA = 0.75


def check_explain_options(
    options: ExplainOptions,
    data_dir: Path,
    framework: Optional[FrameworkType],
    architecture: Optional[str],
) -> None:
    """
    Raise ``ValueError`` when heatmaps cannot be made or must not go to the chosen folder.

    The folder must be new or empty, which keeps heatmaps of different models apart and leaves
    an image folder named by mistake untouched.
    """
    if options.max_images < 1:
        raise ValueError(_("--explain-max must be at least 1."))
    if framework != FrameworkType.PYTORCH:
        raise ValueError(_("--explain-dir supports PyTorch models only."))
    if str(architecture or "").strip().lower() not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            _("--explain-dir does not support architecture {arch}. Supported: {known}").format(
                arch=architecture, known=", ".join(SUPPORTED_ARCHITECTURES)
            )
        )

    out = Path(options.output_dir).expanduser().resolve()
    data = Path(data_dir).expanduser().resolve()
    for split in (data, data.parent / "train", data.parent / "test"):
        if out == split or split in out.parents:
            raise ValueError(
                _("--explain-dir must be outside the dataset folder {path}: its subfolders "
                  "would be read as classes.").format(path=split)
            )
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(_("--explain-dir must be a new or empty folder: {path}").format(path=out))


def select_for_explanation(
    samples: Sequence[MisclassifiedSample], limit: int
) -> list[MisclassifiedSample]:
    """
    Up to *limit* samples, taken in turn from each true class, most confident errors first.

    *samples* is ordered by class, so its first rows can all belong to a single class.
    """
    by_class: dict[str, list[MisclassifiedSample]] = {}
    for s in samples:
        by_class.setdefault(s.true_label, []).append(s)
    queues = [sorted(group, key=lambda s: -s.confidence) for group in by_class.values()]
    longest = max((len(q) for q in queues), default=0)
    in_turn = [q[rank] for rank in range(longest) for q in queues if rank < len(q)]
    return in_turn[:limit]


def grad_cam(model: Any, x: Any, class_indices: Sequence[int]) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Grad-CAM maps of one image for each of *class_indices*, and the class probabilities.

    *x* is a preprocessed ``1 x C x H x W`` batch. The maps have the resolution of the ResNet's
    last stage and hold only positive evidence. Parameter gradients are switched off on *model*.
    """
    import torch

    captured: list[torch.Tensor] = []

    def start_graph_here(_module, _inputs, output):
        # Gradients are needed only down to these features, so the graph begins at them.
        features = output.detach().requires_grad_(True)
        captured.append(features)
        return features

    model.requires_grad_(False)
    handle = model.layer4.register_forward_hook(start_graph_here)
    try:
        with torch.enable_grad():
            logits = model(x)
    finally:
        handle.remove()

    features = captured[0]
    maps: list[np.ndarray] = []
    for index in class_indices:
        (grad,) = torch.autograd.grad(logits[0, int(index)], features, retain_graph=True)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * features.detach()).sum(dim=1).clamp(min=0)[0]
        maps.append(cam.float().cpu().numpy())
    probabilities = torch.softmax(logits.detach()[0].float(), dim=0).cpu().numpy()
    return maps, probabilities


def overlay_heatmap(image: np.ndarray, strength: np.ndarray) -> np.ndarray:
    """
    Blend *strength* (``h x w``, 0 to 1) over a grey version of *image* (``H x W x 3``, uint8).

    Weak evidence is a faint red and strong evidence an opaque yellow; the grey base keeps
    both distinguishable from skin tones.
    """
    from PIL import Image

    height, width = image.shape[:2]
    resized = Image.fromarray(strength.astype(np.float32)).resize(
        (width, height), Image.BILINEAR
    )
    s = np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)[..., None]
    grey = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    color = np.concatenate([np.full_like(s, 255.0), 255.0 * s, np.zeros_like(s)], axis=2)
    alpha = _MAX_OVERLAY_ALPHA * s
    return np.clip(grey[..., None] * (1.0 - alpha) + color * alpha, 0, 255).astype(np.uint8)


def _compose_panels(panels: Sequence[np.ndarray], captions: Sequence[str]) -> Any:
    """Place *panels* side by side under their *captions*; returns a PIL image."""
    from PIL import Image, ImageDraw

    height, width = panels[0].shape[:2]
    sheet = Image.new("RGB", (width * len(panels), height + _CAPTION_HEIGHT), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (panel, caption) in enumerate(zip(panels, captions)):
        # Pillow's built-in bitmap font raises on characters outside Latin-1.
        text = caption.encode("latin-1", "replace").decode("latin-1")
        draw.text((i * width + 3, 2), text, fill="black")
        sheet.paste(Image.fromarray(panel), (i * width, _CAPTION_HEIGHT))
    return sheet


def _output_path(root: Path, sample: MisclassifiedSample) -> Path:
    source = Path(sample.path)
    # Another extension becomes part of the name, so a.png and a.jpg do not collide.
    name = source.stem if source.suffix == ".jpg" else f"{source.stem}_{source.suffix[1:]}"
    return root / f"{sample.true_label}_as_{sample.predicted_label}" / f"{name}.jpg"


def write_explanations(
    model: Any,
    samples: Sequence[MisclassifiedSample],
    class_names: Sequence[str],
    options: ExplainOptions,
    *,
    transform: Any,
    normalize_mean: Sequence[float],
    normalize_std: Sequence[float],
    device: Any,
) -> int:
    """
    Write one heatmap file per selected sample and set its ``explanation_path``.

    *transform* is the evaluation transform ending in normalization by *normalize_mean* and
    *normalize_std*. Returns the number of files written; unreadable images are skipped.
    """
    from mb.data.media_utils import open_rgb_tolerating_truncation

    root = Path(options.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    selected = select_for_explanation(samples, options.max_images)
    index_of = {name: i for i, name in enumerate(class_names)}
    mean = np.asarray(normalize_mean, dtype=np.float32)
    std = np.asarray(normalize_std, dtype=np.float32)

    written = 0
    for sample in selected:
        try:
            source, _truncated = open_rgb_tolerating_truncation(Path(sample.path))
        except Exception as e:
            logger.warning(
                _("No heatmap for {path}: the image could not be read ({err})").format(
                    path=sample.path, err=e
                )
            )
            continue
        x = transform(source)
        predicted, true = index_of[sample.predicted_label], index_of[sample.true_label]
        maps, probabilities = grad_cam(model, x.unsqueeze(0).to(device), [predicted, true])

        seen = x.permute(1, 2, 0).cpu().numpy() * std + mean
        image = np.clip(seen * 255.0 + 0.5, 0, 255).astype(np.uint8)
        peak = max(float(m.max()) for m in maps)
        scale = 1.0 / peak if peak > 0 else 0.0
        sheet = _compose_panels(
            [image, *(overlay_heatmap(image, m * scale) for m in maps)],
            [
                _("Model input"),
                _("Predicted: {name} ({pct:.1f}%)").format(
                    name=sample.predicted_label, pct=100.0 * float(probabilities[predicted])
                ),
                _("Folder: {name} ({pct:.1f}%)").format(
                    name=sample.true_label, pct=100.0 * float(probabilities[true])
                ),
            ],
        )
        out = _output_path(root, sample)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=90)
        sample.explanation_path = str(out)
        written += 1

    logger.info(
        _("Wrote {n} heatmaps for {total} listed images to {path}").format(
            n=written, total=len(samples), path=root
        )
    )
    return written
