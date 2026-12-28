"""What the tools return; the models are published as output schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from mb.mcp_server.jobs import JobState


def limit_lists(value: Any, limit: int, totals: Dict[str, int], path: str = "") -> Any:
    """*value* with every list cut to *limit* entries; *totals* gets the full lengths by path."""
    if isinstance(value, dict):
        return {
            k: limit_lists(v, limit, totals, f"{path}.{k}" if path else str(k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        if len(value) > limit:
            totals[path] = max(totals.get(path, 0), len(value))
        return [limit_lists(v, limit, totals, f"{path}[]") for v in value[:limit]]
    return value


class ErrorInfo(BaseModel):
    code: str
    message: str


class Limited(BaseModel):
    truncated: Dict[str, int] = Field(
        default_factory=dict,
        description="Lists that were cut, by path, with their full length. Empty if none was.",
    )


class ModelInfo(Limited):
    path: str
    size_bytes: int
    framework: Optional[str]
    details: Optional[Dict[str, Any]] = Field(description="Contents; depends on the framework.")
    details_error: Optional[ErrorInfo] = Field(
        description="Why the contents could not be read, if so."
    )
    registered_architectures: Dict[str, List[str]]


class ClassCount(BaseModel):
    name: str
    count: int


class SplitInfo(BaseModel):
    exists: bool
    classes: List[ClassCount]
    total: int


class DatasetInfo(Limited):
    data_dir: str
    splits: Dict[str, SplitInfo]


class SpaceEstimate(Limited):
    operation: str
    ok: bool = Field(description="Whether the estimate fits into the free space.")
    estimated_need_bytes: int
    free_bytes: int
    file_count: int
    source_total_bytes: int
    target_path: str
    message: str


class TextCheck(BaseModel):
    key: str
    name: str
    ok: bool
    detail: str


class TextVerification(Limited):
    data_dir: str
    ok: bool = Field(description="Whether every check passed.")
    checks: List[TextCheck]
    file_sha256: Dict[str, str]


class TextRun(BaseModel):
    run: str
    backend: str
    model_id: str
    gold_ap: Optional[float]
    full_ap: Optional[float]
    recall_at_p90: Optional[float]
    gold_fpr: Optional[float]
    ece: Optional[float]


class TextRunComparison(Limited):
    runs: List[TextRun]
    skipped: List[str] = Field(description="Folders without a metrics.json.")


class JobSummary(BaseModel):
    job_id: str
    tool: str
    state: JobState
    created_at: str
    started_at: Optional[str]
    cancel_requested: bool


class JobStatus(JobSummary, Limited):
    arguments: Dict[str, Any]
    message: Optional[str] = Field(description="Latest progress message.")
    fraction: Optional[float] = Field(description="Progress from 0 to 1; null if unknown.")
    updated_at: Optional[str] = Field(description="Last sign of life of the process.")
    result: Optional[Dict[str, Any]] = Field(description="Set once the job has succeeded.")
    partial_result: Optional[Dict[str, Any]] = Field(
        description="What a failed or cancelled job left that can be used, such as a model."
    )
    error: Optional[ErrorInfo]


class JobList(BaseModel):
    jobs: List[JobSummary]
    total: int


class JobLog(BaseModel):
    job_id: str
    state: JobState
    lines: List[str]
