"""``--json``: stdout holds exactly one envelope, for results as well as errors."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from mb.cancellation import OperationCancelled
from mb.cli import main
from mb.info_inspect import dataset_info_text, model_info_text
from mb.models.types import (
    EvaluateSubcommand,
    InfoSubcommand,
    ModelBuildStepCommand,
    TextSubcommand,
)
from mb.utils.command_output import ErrorCode, error_code_for, to_json_value
from mb.utils.constants import ModelBuilderTaskType
from mb.utils.torch_loading import UnsafeTorchFileError
from mb.utils.translations import _

from tests.fixtures.text_dataset import write_text_dataset

INFO = ModelBuilderTaskType.INFO.value
TEXT = ModelBuilderTaskType.TEXT.value


@pytest.fixture
def run_json(capsys: pytest.CaptureFixture[str]):
    def run(*argv: str) -> Tuple[int, Dict[str, Any]]:
        capsys.readouterr()
        code = main([*argv, "--json"])
        envelope = json.loads(capsys.readouterr().out)
        assert envelope["schema"] == 1
        assert ("result" in envelope) is envelope["ok"]
        assert ("error" in envelope) is not envelope["ok"]
        return code, envelope

    return run


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    path = tmp_path / "m.keras"
    path.write_bytes(b"x" * 10)
    return path


def test_info_model(run_json, model_file: Path) -> None:
    code, env = run_json(INFO, InfoSubcommand.MODEL.value, "--path", str(model_file))
    assert code == 0
    assert env["command"] == "info model"
    assert env["result"]["path"] == str(model_file.resolve())
    assert env["result"]["size_bytes"] == 10
    assert env["result"]["framework"] == "keras"
    assert env["result"]["details"] is None
    assert env["result"]["details_error"] is None


def test_info_model_details(run_json, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    path = tmp_path / "m.pth"
    torch.save({"model_state_dict": {"w": torch.zeros(4, 4)}, "epoch": 3}, path)
    code, env = run_json(INFO, InfoSubcommand.MODEL.value, "--path", str(path))
    assert code == 0
    assert env["result"]["details"] == {
        "tensor_count": 1,
        "parameter_count": 16,
        "weight_bytes": 64,
        "is_checkpoint": True,
        "other_checkpoint_keys": ["epoch"],
    }


def test_info_model_reports_unreadable_contents(run_json, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    path = tmp_path / "broken.pth"
    path.write_bytes(b"not a model")
    code, env = run_json(INFO, InfoSubcommand.MODEL.value, "--path", str(path))
    assert code == 0
    assert env["result"]["details"] is None
    assert env["result"]["details_error"]["code"] in {c.value for c in ErrorCode}


def test_info_model_missing(run_json, tmp_path: Path) -> None:
    path = tmp_path / "nope.pth"
    code, env = run_json(INFO, InfoSubcommand.MODEL.value, "--path", str(path))
    assert code == 1
    assert env["error"] == {
        "code": "not_found",
        "message": _("Model path not found: {path}").format(path=path),
    }


def test_info_dataset(run_json, two_class_classification_data_dir: Path) -> None:
    data = two_class_classification_data_dir
    code, env = run_json(INFO, InfoSubcommand.DATASET.value, "--data-dir", str(data))
    assert code == 0
    assert env["result"]["splits"]["test"] == {
        "exists": True,
        "classes": [{"name": "class_a", "count": 2}, {"name": "class_b", "count": 2}],
        "total": 4,
    }


def test_text_output_without_json(
    capsys: pytest.CaptureFixture[str], model_file: Path, two_class_classification_data_dir: Path
) -> None:
    data = two_class_classification_data_dir
    assert main([INFO, InfoSubcommand.MODEL.value, "--path", str(model_file)]) == 0
    assert capsys.readouterr().out == model_info_text(model_file) + "\n"
    assert main([INFO, InfoSubcommand.DATASET.value, "--data-dir", str(data)]) == 0
    assert capsys.readouterr().out == dataset_info_text(data) + "\n"


def test_prints_go_to_stderr(
    run_json, model_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mb.info_inspect import model_info

    def noisy(path: Path):
        print("noise from a library")
        return model_info(path)

    before = sys.stdout
    monkeypatch.setattr("mb.cli.model_info", noisy)
    code, env = run_json(INFO, InfoSubcommand.MODEL.value, "--path", str(model_file))
    assert code == 0 and env["ok"]
    assert sys.stdout is before


@pytest.mark.parametrize(
    "exc, exit_code, error_code",
    [(KeyboardInterrupt(), 130, "cancelled"), (RuntimeError("boom"), 1, "failed")],
)
def test_exceptions_become_errors(
    run_json,
    model_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException,
    exit_code: int,
    error_code: str,
) -> None:
    def raising(_path: Path):
        raise exc

    monkeypatch.setattr("mb.cli.model_info", raising)
    code, env = run_json(INFO, InfoSubcommand.MODEL.value, "--path", str(model_file))
    assert code == exit_code
    assert env["error"]["code"] == error_code


def test_missing_config_file(run_json, model_file: Path, tmp_path: Path) -> None:
    code, env = run_json(
        "--config", str(tmp_path / "nope.yaml"), INFO, "model", "--path", str(model_file)
    )
    assert code == 1
    assert env["error"]["code"] == "not_found"


def test_text_verify_failure_is_a_result(run_json, tmp_path: Path) -> None:
    d = write_text_dataset(tmp_path / "ds")
    argv: List[str] = [TEXT, TextSubcommand.VERIFY.value, "--data-dir", str(d)]
    code, env = run_json(*argv)
    assert code == 0
    assert env["result"]["ok"] is True
    assert {"texts_unique", "groups_in_one_split"} <= {c["key"] for c in env["result"]["checks"]}

    with open(d / "dataset.tsv", "a", encoding="utf-8") as f:
        f.write("extra\t0\ttrain\n")
    code, env = run_json(*argv)
    assert code == 1
    assert env["ok"] is True
    assert env["result"]["ok"] is False


def test_text_compare(run_json, tmp_path: Path) -> None:
    run = tmp_path / "run1"
    run.mkdir()
    (run / "metrics.json").write_text('{"test": {"gold": {"ap": 0.5, "ece": NaN}}}', "utf-8")
    empty = tmp_path / "run2"
    empty.mkdir()
    code, env = run_json(TEXT, TextSubcommand.COMPARE.value, str(run), str(empty))
    assert code == 0
    (row,) = env["result"]["runs"]
    assert (row["run"], row["gold_ap"], row["ece"]) == ("run1", 0.5, None)
    assert env["result"]["skipped"] == [str(empty)]

    code, env = run_json(TEXT, TextSubcommand.COMPARE.value, str(empty))
    assert code == 1
    assert env["error"]["code"] == "not_found"


@pytest.mark.parametrize("sub", [TextSubcommand.EVALUATE.value, TextSubcommand.SCORE.value])
def test_text_commands_without_run_dir(run_json, tmp_path: Path, sub: str) -> None:
    argv = [TEXT, sub, "--model", str(tmp_path)]
    if sub == TextSubcommand.SCORE.value:
        lines = tmp_path / "in.txt"
        lines.write_text("a\n", encoding="utf-8")
        argv += ["--input", str(lines), "--output", str(tmp_path / "out.tsv")]
    code, env = run_json(*argv)
    assert code == 1
    assert env["command"] == f"text {sub}"
    assert env["error"]["code"] == "not_found"


@pytest.mark.parametrize("sub", list(EvaluateSubcommand))
def test_evaluate(run_json, tmp_path: Path, sub: EvaluateSubcommand) -> None:
    model = tmp_path / "w.pt"
    model.write_bytes(b"")
    data = tmp_path / "data"
    data.mkdir()
    argv = [ModelBuilderTaskType.EVALUATE.value, sub.value, "--dry-run", "--data-dir", str(data)]
    if sub == EvaluateSubcommand.COMPARE:
        argv += ["--model-a", str(model), "--model-b", str(model)]
    else:
        argv += ["--model", str(model)]

    code, env = run_json(*argv)
    assert code == 1
    assert env["error"]["code"] == "invalid_input"

    code, env = run_json(*argv, "--architecture", "resnet18")
    assert code == 0
    assert env["result"]["dry_run"] is True


def test_estimate_space_shortage_is_a_result(
    run_json, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw_data"
    (raw / "only_class").mkdir(parents=True)
    monkeypatch.setattr("mb.space_estimate._disk_free_bytes", lambda _path: 0)
    code, env = run_json(
        ModelBuilderTaskType.DATA.value,
        ModelBuildStepCommand.ESTIMATE_SPACE.value,
        "--operation",
        ModelBuildStepCommand.CONVERT.value,
        "--raw-data-dir",
        str(raw),
    )
    assert code == 2
    assert env["ok"] is True
    assert env["result"]["ok"] is False


def test_to_json_value() -> None:
    np = pytest.importorskip("numpy")
    value = {
        "nan": float("nan"),
        "inf": np.float32("inf"),
        "n": np.int64(3),
        "flag": np.bool_(True),
        "arr": np.array([1.0, float("nan")]),
        "path": Path("a"),
        "code": ErrorCode.FAILED,
        1: (1, 2),
    }
    assert to_json_value(value) == {
        "nan": None,
        "inf": None,
        "n": 3,
        "flag": True,
        "arr": [1.0, None],
        "path": "a",
        "code": "failed",
        "1": [1, 2],
    }
    with pytest.raises(TypeError):
        to_json_value({"x": object()})


@pytest.mark.parametrize(
    "exc, code",
    [
        (UnsafeTorchFileError("x"), ErrorCode.UNSAFE_FILE),
        (FileNotFoundError("x"), ErrorCode.NOT_FOUND),
        (ImportError("x"), ErrorCode.MISSING_DEPENDENCY),
        (NotImplementedError("x"), ErrorCode.NOT_IMPLEMENTED),
        (ValueError("x"), ErrorCode.INVALID_INPUT),
        (OperationCancelled(), ErrorCode.CANCELLED),
        (OSError("x"), ErrorCode.FAILED),
    ],
)
def test_error_codes(exc: BaseException, code: ErrorCode) -> None:
    assert error_code_for(exc) == code
