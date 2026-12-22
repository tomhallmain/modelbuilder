"""``--positive-classes``: errors counted between a positive and a negative class group."""

from __future__ import annotations

from pathlib import Path

import pytest

from mb.cli import create_parser, main
from mb.evaluate._contracts import CompareRequest, MetricsRequest
from mb.evaluate._positive_group import binary_group_metrics, positive_class_indices
from mb.evaluate.compare import run_compare
from mb.evaluate.metrics import run_metrics
from mb.evaluate.misclassified import format_misclassified_listing, run_misclassified
from mb.models.types import FrameworkType, LabelMode, ModelType
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.translations import _

from tests.test_utils import default_pipeline_config_path

CLASSES = ["a", "b", "c", "d"]
# Rows are true classes. With a and b positive: 5 misses, 3 false alarms, 7 within-group.
MATRIX = [
    [10, 2, 1, 0],
    [1, 12, 0, 4],
    [3, 0, 20, 3],
    [0, 0, 1, 30],
]


def test_group_counts_and_rates_hand_computed() -> None:
    m = binary_group_metrics(MATRIX, CLASSES, positive_class_indices(["b", "a"], CLASSES))
    assert m is not None
    assert (m.positive_classes, m.negative_classes) == (["a", "b"], ["c", "d"])
    assert (m.true_positives, m.false_negatives) == (25, 5)
    assert (m.false_positives, m.true_negatives) == (3, 54)
    assert m.within_group_errors == 7
    assert m.errors == 8
    assert m.false_negative_rate == pytest.approx(5 / 30)
    assert m.false_positive_rate == pytest.approx(3 / 57)
    assert m.error_rate == pytest.approx(8 / 87)
    assert m.precision == pytest.approx(25 / 28)
    assert m.recall == pytest.approx(25 / 30)
    assert m.f1 == pytest.approx(50 / 58)


def test_no_grouping_gives_no_result() -> None:
    assert binary_group_metrics(MATRIX, CLASSES, positive_class_indices((), CLASSES)) is None


def test_group_absent_from_split_has_zero_rates() -> None:
    m = binary_group_metrics([[0, 0], [0, 4]], ["a", "b"], frozenset({0}))
    assert m is not None
    assert m.n_positive == 0
    assert (m.false_negative_rate, m.precision, m.recall, m.f1) == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("names", [["a", "typo"], CLASSES])
def test_unknown_or_all_classes_are_rejected(names: list[str]) -> None:
    with pytest.raises(ValueError):
        positive_class_indices(names, CLASSES)


@pytest.mark.parametrize(
    "sub, model_args",
    [
        ("metrics", ["--model", "m"]),
        ("misclassified", ["--model", "m"]),
        ("compare", ["--model-a", "m", "--model-b", "m"]),
    ],
)
def test_option_parses_and_dry_run_checks_names(
    tmp_path: Path, sub: str, model_args: list[str]
) -> None:
    model = tmp_path / "m.pt"
    model.write_bytes(b"")
    data = tmp_path / "data"
    for name in CLASSES:
        (data / name).mkdir(parents=True)
    argv = [
        "--config", str(default_pipeline_config_path()),
        ModelBuilderTaskType.EVALUATE.value, sub, "--dry-run",
        *[str(model) if a == "m" else a for a in model_args],
        "--data-dir", str(data), "--architecture", "resnet18",
        "--positive-classes",
    ]
    assert create_parser().parse_args([*argv, "a", "b"]).positive_classes == ["a", "b"]
    assert main([*argv, "a", "b"]) == 0
    assert main([*argv, "typo"]) == 1


def test_multi_label_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_metrics(
            MetricsRequest(
                model_path=tmp_path / "m.pth",
                data_dir=tmp_path,
                model_type=ModelType.IMAGE_CLASSIFICATION,
                label_mode=LabelMode.MULTI_LABEL,
                positive_classes=("a",),
            )
        )


@pytest.fixture
def constant_models(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Two resnet18 checkpoints that always predict a and c, and two images per class."""
    torch = pytest.importorskip("torch")
    from PIL import Image

    from mb.models.frameworks.pytorch.trainer import PyTorchTrainer

    data = tmp_path / "data"
    for name in CLASSES:
        (data / name).mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (32, 32), color=(i * 40, 0, 0)).save(data / name / f"{i}.jpg")

    paths = []
    for predicted in (0, 2):
        model = PyTorchTrainer(device="cpu").create_model(
            "resnet18", num_classes=len(CLASSES), pretrained=False
        )
        head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            head.bias[predicted] = 5.0
        path = tmp_path / f"m{predicted}.pth"
        torch.save(model.state_dict(), path)
        paths.append(path)
    return data, paths[0], paths[1]


@pytest.mark.requires_torch
def test_misclassified_lists_only_cross_group_errors(constant_models) -> None:
    data, model_a, _model_c = constant_models
    common = dict(
        model_path=model_a,
        data_dir=data,
        model_type=ModelType.IMAGE_CLASSIFICATION,
        framework=FrameworkType.PYTORCH,
        architecture="resnet18",
        image_size=32,
        batch_size=3,
        device="cpu",
    )
    assert len(run_misclassified(MetricsRequest(**common)).samples) == 6

    req = MetricsRequest(**common, positive_classes=("a", "b"))
    listing = run_misclassified(req)
    assert listing.n_misclassified == 6
    assert [s.true_label for s in listing.samples] == ["c", "c", "d", "d"]
    assert listing.binary is not None
    assert (listing.binary.false_positives, listing.binary.false_negatives) == (4, 0)
    assert listing.binary.within_group_errors == 2
    assert run_metrics(req).binary == listing.binary

    cap_hint = _(
        "(Increase --max-report to print more rows; totals above are for the full split.)"
    )
    assert cap_hint not in format_misclassified_listing(listing)
    capped = run_misclassified(req, max_report=1)
    assert len(capped.samples) == 1
    assert capped.binary == listing.binary
    assert cap_hint in format_misclassified_listing(capped)


@pytest.mark.requires_torch
@pytest.mark.parametrize("positive, expected", [(("a", "b"), 8), (("a", "c"), 0)])
def test_compare_lists_only_group_disagreements(constant_models, positive, expected) -> None:
    data, model_a, model_c = constant_models
    report = run_compare(
        CompareRequest(
            model_path_a=model_a,
            model_path_b=model_c,
            data_dir=data,
            model_type=ModelType.IMAGE_CLASSIFICATION,
            framework_a=FrameworkType.PYTORCH,
            framework_b=FrameworkType.PYTORCH,
            architecture="resnet18",
            image_size=32,
            batch_size=3,
            device="cpu",
            positive_classes=positive,
        )
    )
    assert report.pred_disagreement == 8
    assert report.group_disagreement == expected
    assert len(report.disagreement_samples) == expected
    assert report.binary_a is not None and report.binary_b is not None
    assert report.binary_a.false_positives == 4
    assert report.binary_b.errors == 4
