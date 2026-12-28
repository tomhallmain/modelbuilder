"""PyTorch files are read as weights only unless the user opts out."""

from __future__ import annotations

from pathlib import Path

import pytest

from mb.cli import main
from mb.info_inspect import model_info_text
from mb.models.types import InfoSubcommand
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.torch_loading import (
    ALLOW_UNSAFE_LOAD_FLAG,
    UnsafeTorchFileError,
    load_torch_file,
    unsafe_torch_loading,
)

torch = pytest.importorskip("torch")


class _TouchOnLoad:
    """Unpickling an instance creates *marker*, standing in for arbitrary code."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


@pytest.fixture
def marker(tmp_path: Path) -> Path:
    return tmp_path / "code_ran"


@pytest.fixture
def payload_file(tmp_path: Path, marker: Path) -> Path:
    path = tmp_path / "payload.pth"
    torch.save({"layer.weight": torch.zeros(2, 2), "extra": _TouchOnLoad(marker)}, path)
    assert not marker.exists()
    return path


def test_weights_load(tmp_path: Path) -> None:
    path = tmp_path / "m.pth"
    torch.save({"model_state_dict": {"w": torch.ones(3)}, "epoch": 2}, path)
    loaded = load_torch_file(path)
    assert loaded["epoch"] == 2
    assert torch.equal(loaded["model_state_dict"]["w"], torch.ones(3))


def test_code_in_file_is_refused(payload_file: Path, marker: Path) -> None:
    with pytest.raises(UnsafeTorchFileError) as ei:
        load_torch_file(payload_file)
    assert ALLOW_UNSAFE_LOAD_FLAG in str(ei.value)
    assert not marker.exists()


def test_opt_out_ends_with_its_block(payload_file: Path, marker: Path) -> None:
    with unsafe_torch_loading():
        load_torch_file(payload_file)
    assert marker.exists()
    marker.unlink()
    with pytest.raises(UnsafeTorchFileError):
        load_torch_file(payload_file)
    assert not marker.exists()


def test_model_info_does_not_run_code(payload_file: Path, marker: Path) -> None:
    assert ALLOW_UNSAFE_LOAD_FLAG in model_info_text(payload_file)
    assert not marker.exists()


@pytest.mark.parametrize("flags, runs", [([], False), ([ALLOW_UNSAFE_LOAD_FLAG], True)])
def test_cli_flag_controls_loading(
    payload_file: Path, marker: Path, flags: list[str], runs: bool
) -> None:
    argv = [
        ModelBuilderTaskType.INFO.value,
        InfoSubcommand.MODEL.value,
        "--path",
        str(payload_file),
        *flags,
    ]
    assert main(argv) == 0
    assert marker.exists() is runs


def test_refused_resume_checkpoint_stops_the_run(payload_file: Path, marker: Path) -> None:
    from mb.models.frameworks.pytorch.trainer import PyTorchTrainer

    trainer = PyTorchTrainer(device="cpu")
    with pytest.raises(UnsafeTorchFileError):
        trainer._load_checkpoint(payload_file, torch.nn.Linear(2, 2))
    assert not marker.exists()
