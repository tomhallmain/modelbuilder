"""What the tool modules share: argument types, annotations and helpers."""

from __future__ import annotations

import re
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Dict, Iterator, List, Optional, Sequence, Tuple

from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from mb.mcp_server.commands import CommandFailed
from mb.mcp_server.jobs import RETENTION_DAYS, Job, UnknownJob
from mb.mcp_server.paths import PathNotAllowed, PathPolicy
from mb.mcp_server.results import JobSummary
from mb.models.types import ArchitectureType
from mb.utils.logging_setup import get_logger

logger = get_logger(__name__)

LIST_LIMIT = 100
MAX_LIST_LIMIT = 1000

PYTORCH_SUFFIXES = (".pth", ".pt")
_HUB_MODEL_NAME = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?")

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
START_JOB = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)

JOB_NOTE = (
    "Runs in the background and returns a job_id at once; poll job_status for progress and the "
    f"result. One job runs at a time, others wait. Finished jobs are kept for {RETENTION_DAYS} days."
)


ModelPath = Annotated[str, Field(description="Absolute path of a PyTorch model file (.pth, .pt).")]
SplitPath = Annotated[
    str,
    Field(description="Absolute path of a labeled split: one subfolder of images per class."),
]
Architecture = Annotated[
    ArchitectureType, Field(description="Architecture the model was trained with.")
]
BatchSize = Annotated[int, Field(ge=1, le=4096)]
ImageSize = Annotated[
    Optional[Annotated[int, Field(ge=1, le=4096)]],
    Field(description="Square input size; default: the architecture's own, or 224."),
]
Device = Annotated[
    Optional[Annotated[str, Field(pattern=r"^(cpu|mps|cuda(:\d+)?)$")]],
    Field(description="cpu, cuda, cuda:N or mps; default: auto."),
]
PositiveClasses = Annotated[
    Optional[Annotated[List[str], Field(min_length=1, max_length=1000)]],
    Field(
        description="Classes forming the positive group for an additional positive/negative result.",
    ),
]
ListLimit = Annotated[
    int, Field(ge=1, le=MAX_LIST_LIMIT, description="Most entries to return per list.")
]
JobId = Annotated[str, Field(description="A job_id returned by this server.")]


@contextmanager
def tool_call(tool: str, **arguments: Any) -> Iterator[None]:
    """Log one tool call with its outcome, and pass expected errors on to the client."""
    status = "cancelled"
    try:
        yield
        status = "ok"
    except (PathNotAllowed, CommandFailed) as e:
        status = "error"
        raise ToolError(str(e)) from e
    except UnknownJob as e:
        status = "error"
        raise ToolError(f"Unknown job: {e}") from e
    except Exception:
        status = "error"
        raise
    finally:
        logger.info("MCP tool %s %r: %s", tool, arguments, status)


def summary(job: Job) -> JobSummary:
    return JobSummary(**summary_fields(job))


def summary_fields(job: Job) -> Dict[str, Any]:
    return {
        "job_id": job.id,
        "tool": job.data["tool"],
        "state": job.state,
        "created_at": job.data["created_at"],
        "started_at": job.data.get("started_at"),
        "cancel_requested": job.cancel_requested,
    }


def options(**values: Any) -> List[str]:
    """``--name=value`` for each value that is set. In this form no value reads as an option."""
    out = []
    for name, value in values.items():
        if value is not None:
            text = value.value if isinstance(value, Enum) else value
            out.append(f"--{name.replace('_', '-')}={text}")
    return out


def model_source(policy: PathPolicy, raw: str) -> Tuple[str, List[Path]]:
    """
    A pretrained model as passed to a command, and the paths this uses. The libraries open
    anything but a Hugging Face name as a path, hence only absolute paths in a root pass.
    """
    if Path(raw).is_absolute():
        folder = policy.directory(raw)
        return str(folder), [folder]
    if not _HUB_MODEL_NAME.fullmatch(raw):
        raise PathNotAllowed(f"Neither a Hugging Face model name nor an absolute path: {raw!r}")
    return raw, []


def name_list(option: str, names: Optional[Sequence[str]]) -> List[str]:
    """``--option NAME...``; in this form a name could read as an option, so such are refused."""
    if not names:
        return []
    if any(n.startswith("-") or not n.strip() for n in names):
        raise ToolError(f"{option}: a name must not be empty or start with '-'.")
    return [f"--{option.replace('_', '-')}", *names]
