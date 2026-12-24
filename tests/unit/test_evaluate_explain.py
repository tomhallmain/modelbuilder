"""Tests for ``mb evaluate misclassified --explain-dir`` (Grad-CAM heatmaps)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from mb.cli import main
from mb.evaluate._contracts import ExplainOptions, MisclassifiedSample
from mb.evaluate.classification.image_explain import (
    check_explain_options,
    overlay_heatmap,
    select_for_explanation,
)
from mb.models.types import FrameworkType

from tests.test_utils import default_pipeline_config_path


def _sample(true: str, confidence: float) -> MisclassifiedSample:
    return MisclassifiedSample(f"{true}{confidence}.jpg", true, "z", confidence)


def _check(
    out: Path,
    data: Path,
    framework: FrameworkType = FrameworkType.PYTORCH,
    arch: str = "resnet34",
    limit: int = 5,
) -> None:
    check_explain_options(ExplainOptions(out, limit), data, framework, arch)


def test_selection_alternates_between_classes_most_confident_first() -> None:
    samples = [_sample("a", 0.4), _sample("a", 0.9), _sample("a", 0.6), _sample("b", 0.5)]
    chosen = select_for_explanation(samples, 3)
    assert [(s.true_label, s.confidence) for s in chosen] == [("a", 0.9), ("b", 0.5), ("a", 0.6)]
    assert len(select_for_explanation(samples, 100)) == 4
    assert select_for_explanation([], 5) == []


def test_output_folder_must_be_new_or_empty(tmp_path: Path) -> None:
    data = tmp_path / "dataset" / "test"
    out = tmp_path / "heatmaps"
    _check(out, data)
    out.mkdir()
    _check(out, data)
    (out / "old.jpg").write_bytes(b"")
    with pytest.raises(ValueError):
        _check(out, data)


@pytest.mark.parametrize("inside", ["test", "test/heatmaps", "train/heatmaps"])
def test_output_folder_must_be_outside_the_dataset_splits(tmp_path: Path, inside: str) -> None:
    dataset = tmp_path / "dataset"
    with pytest.raises(ValueError):
        _check(dataset / inside, dataset / "test")


def test_unsupported_models_and_limits_are_rejected(tmp_path: Path) -> None:
    data, out = tmp_path / "test", tmp_path / "out"
    with pytest.raises(ValueError):
        _check(out, data, framework=FrameworkType.KERAS)
    with pytest.raises(ValueError):
        _check(out, data, arch="convnext_tiny")
    with pytest.raises(ValueError):
        _check(out, data, limit=0)


def test_overlay_is_grey_without_evidence_and_colored_with_it() -> None:
    image = np.full((8, 8, 3), (200, 100, 50), dtype=np.uint8)
    blank = overlay_heatmap(image, np.zeros((2, 2)))
    assert blank.shape == image.shape and blank.dtype == np.uint8
    assert (blank[..., 0] == blank[..., 1]).all() and (blank[..., 1] == blank[..., 2]).all()
    strong = overlay_heatmap(image, np.ones((2, 2)))
    assert (strong[..., 0] > strong[..., 2]).all()


def _cli(model: Path, data: Path, *extra: str) -> int:
    return main(
        [
            "--config",
            str(default_pipeline_config_path()),
            "evaluate",
            "misclassified",
            "--model",
            str(model),
            "--data-dir",
            str(data),
            "--architecture",
            "resnet18",
            "--image-size",
            "64",
            "--device",
            "cpu",
            *extra,
        ]
    )


def test_dry_run_checks_the_heatmap_options(tmp_path: Path) -> None:
    model = tmp_path / "m.pth"
    model.write_bytes(b"")
    data = tmp_path / "test"
    data.mkdir()
    out = tmp_path / "heatmaps"
    assert _cli(model, data, "--dry-run", "--explain-dir", str(out)) == 0
    assert not out.exists()
    assert _cli(model, data, "--dry-run", "--explain-dir", str(data / "x")) == 1
    assert _cli(model, data, "--dry-run", "--explain-max", "5") == 1


@pytest.mark.requires_torch
def test_grad_cam_matches_the_class_weights_of_a_resnet() -> None:
    """With only average pooling before the head, Grad-CAM reduces to the head's weights."""
    torch = pytest.importorskip("torch")

    from mb.evaluate.classification.image_explain import grad_cam
    from mb.models.frameworks.pytorch.trainer import PyTorchTrainer

    torch.manual_seed(0)
    model = PyTorchTrainer(device="cpu").create_model("resnet18", num_classes=3, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 64, 64)
    kept = []
    handle = model.layer4.register_forward_hook(lambda _m, _i, out: kept.append(out.detach()))
    with torch.no_grad():
        logits = model(x)
    handle.remove()

    maps, probabilities = grad_cam(model, x, [2, 0])
    features = kept[0][0]
    cells = features.shape[1] * features.shape[2]
    for cam, index in zip(maps, [2, 0]):
        weights = model.fc.weight[index].detach() / cells
        expected = (weights[:, None, None] * features).sum(dim=0).clamp(min=0).numpy()
        np.testing.assert_allclose(cam, expected, atol=1e-5)
    np.testing.assert_allclose(
        probabilities, torch.softmax(logits[0], dim=0).numpy(), atol=1e-5
    )


@pytest.mark.requires_torch
def test_cli_writes_heatmaps_and_links_them_in_the_csv(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from PIL import Image

    from mb.models.frameworks.pytorch.trainer import PyTorchTrainer

    data = tmp_path / "data"
    for name in ("a", "b", "c"):
        (data / name).mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (80, 60), color=(i * 90, 40, 0)).save(data / name / f"{i}.jpg")
    model = PyTorchTrainer(device="cpu").create_model("resnet18", num_classes=3, pretrained=False)
    with torch.no_grad():
        # Always predicts class a, which makes all four images of b and c errors.
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor([5.0, 0.0, 0.0]))
    model_path = tmp_path / "m.pth"
    torch.save(model.state_dict(), model_path)

    out, table = tmp_path / "heatmaps", tmp_path / "errors.csv"
    extra = ["--explain-dir", str(out), "--explain-max", "3", "--output", str(table)]
    assert _cli(model_path, data, *extra) == 0

    with table.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    linked = [Path(r["explanation_path"]) for r in rows if r["explanation_path"]]
    assert len(linked) == 3
    assert {p.parent.name for p in linked} == {"b_as_a", "c_as_a"}
    assert sorted(linked) == sorted(out.rglob("*.jpg"))
    with Image.open(linked[0]) as sheet:
        assert sheet.width == 3 * 64 and sheet.height > 64

    # A second run would mix its files with these.
    assert _cli(model_path, data, *extra) == 1
