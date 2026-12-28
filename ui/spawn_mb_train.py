"""Launch ``mb train --train-args-json`` in a detached OS process (GUI long runs)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

from mb.training.run_args import TrainingRunArgs
from mb.utils.cli_process import spawn_detached_cli


def spawn_mb_train_subprocess(
    run_args: TrainingRunArgs,
    *,
    pipeline_config: Path | None,
    log_file: Path,
) -> Tuple[subprocess.Popen, Path]:
    """
    Start training in a subprocess that is not tied to the GUI process lifetime.

    Writes *run_args* to a temporary JSON file (returned as the second element).
    Stdout and stderr of the child are written to *log_file*.

    Returns:
        ``(popen, json_path)`` — you may delete *json_path* after start if desired.
    """
    fd, tmp = tempfile.mkstemp(prefix="mb_train_args_", suffix=".json")
    json_path = Path(tmp)
    try:
        json_path.write_text(
            json.dumps(run_args.to_json_dict(), indent=2),
            encoding="utf-8",
        )
    finally:
        os.close(fd)

    args = []
    if pipeline_config is not None:
        args.extend(["--config", str(pipeline_config)])
    args.extend(["train", "--train-args-json", str(json_path)])
    return spawn_detached_cli(args, log_file=log_file), json_path
