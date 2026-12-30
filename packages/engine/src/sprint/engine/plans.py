"""Mandatory two-stage synchronous preflight plans for SprintEngine v0.2."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ._runtime import ExecutionControl

if TYPE_CHECKING:
    from ._managed import ComparisonSummary
    from .diagnostics import DiagnosticReport
    from .metrics import EvaluationReport
    from .results import OptimizationResult, SearchResult
    from .tasks import Task

__all__ = [
    "BaselineReusePlan",
    "BudgetPlan",
    "ComparisonPlan",
    "DatasetMutationPlan",
    "DiagnosticPlan",
    "EvaluationPlan",
    "OptimizationPlan",
    "ReplayPlan",
]


def _ensure_executable(ok: bool, errors: tuple[str, ...]) -> None:
    if not ok:
        message = "; ".join(errors) if errors else "Plan preflight validation failed"
        raise ValueError(message)


@dataclass(frozen=True)
class BaselineReusePlan:
    """Read-only baseline validation reuse decision surfaced on OptimizationPlan."""

    mode: Literal["auto", "explicit", "disabled"]
    reused: bool
    dataset_version: str
    program_id: str
    model_profile_digest: str
    source_ref: str | None = None
    source_kind: Literal["evaluate", "search"] | None = None
    baseline_score: float | None = None
    records_digest: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class BudgetPlan:
    """Estimated call budget breakdown surfaced on OptimizationPlan."""

    validation_size: int
    seed_val_calls: int
    search_budget_calls: int
    max_metric_calls: int
    estimated_min_task_calls: int
    estimated_max_task_calls: int


@dataclass(frozen=True)
class EvaluationPlan:
    """Preflight plan for ``task.evaluate(...)`` executed synchronously via ``.execute()``."""

    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    task_id: str
    revision: int
    dataset_version: str
    program_id: str
    split: str
    spec_id: str | None = None
    model_profile_id: str | None = None
    model_profile_digest: str | None = None
    sample_count: int = 0
    estimated_task_calls: int = 0
    _executor: Callable[[ExecutionControl | None], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def execute(self, *, control: ExecutionControl | None = None) -> EvaluationReport:
        _ensure_executable(self.ok, self.errors)
        assert self._executor is not None
        return self._executor(control)


@dataclass(frozen=True)
class OptimizationPlan:
    """Preflight plan for ``task.optimize(...)`` executed synchronously via ``.execute()``."""

    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    task_id: str
    revision: int
    dataset_version: str
    program_id: str
    mode: Literal["search", "run"]
    baseline_reuse: BaselineReusePlan
    budget: BudgetPlan
    spec_id: str | None = None
    model_profile_id: str | None = None
    model_profile_digest: str | None = None
    reflection_profile_id: str | None = None
    estimated_task_calls: int = 0
    _executor: Callable[[ExecutionControl | None], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def execute(
        self, *, control: ExecutionControl | None = None
    ) -> SearchResult | OptimizationResult:
        _ensure_executable(self.ok, self.errors)
        assert self._executor is not None
        return self._executor(control)


@dataclass(frozen=True)
class ReplayPlan:
    """Preflight plan for ``task.replay(...)`` executed synchronously via ``.execute()``."""

    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    task_id: str
    revision: int
    dataset_version: str
    split: str
    prediction_count: int = 0
    candidate_ref: tuple[str, str] | None = None
    estimated_task_calls: int = 0
    _executor: Callable[[ExecutionControl | None], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def execute(self, *, control: ExecutionControl | None = None) -> EvaluationReport:
        _ensure_executable(self.ok, self.errors)
        assert self._executor is not None
        return self._executor(control)


@dataclass(frozen=True)
class DiagnosticPlan:
    """Preflight plan for ``task.diagnose(...)`` executed synchronously via ``.execute()``."""

    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    task_id: str
    revision: int
    dataset_version: str
    split: str
    source_refs: tuple[str, ...] = ()
    ref: str | None = None
    estimated_task_calls: int = 0
    _executor: Callable[[ExecutionControl | None], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def execute(self, *, control: ExecutionControl | None = None) -> DiagnosticReport:
        _ensure_executable(self.ok, self.errors)
        assert self._executor is not None
        return self._executor(control)


@dataclass(frozen=True)
class ComparisonPlan:
    """Preflight plan for ``task.compare(...)`` executed synchronously via ``.execute()``."""

    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    task_id: str
    revision: int
    dataset_version: str
    split: str | None = None
    baseline_ref: str | tuple[str, str] | None = None
    report_refs: tuple[str | tuple[str, str], ...] = ()
    comparison_ref: str | None = None
    estimated_task_calls: int = 0
    _executor: Callable[[ExecutionControl | None], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def execute(self, *, control: ExecutionControl | None = None) -> ComparisonSummary:
        _ensure_executable(self.ok, self.errors)
        assert self._executor is not None
        return self._executor(control)


@dataclass(frozen=True)
class DatasetMutationPlan:
    """Preflight plan for ``task.datasets.apply_reviews`` / ``add_samples``."""

    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    task_id: str
    revision: int
    dataset_version: str
    new_version: str | None = None
    operation: Literal["apply_reviews", "add_samples"] = "apply_reviews"
    affected_count: int = 0
    _executor: Callable[[ExecutionControl | None], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def execute(self, *, control: ExecutionControl | None = None) -> Task:
        _ensure_executable(self.ok, self.errors)
        assert self._executor is not None
        return self._executor(control)
