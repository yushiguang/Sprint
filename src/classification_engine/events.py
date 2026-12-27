"""Versioned execution events, progress snapshots, partial results, and handler protocol."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from .results import RuntimeStatistics, SearchResult

__all__ = [
    "EVENT_SCHEMA_VERSION",
    "CandidateValidated",
    "EvaluationFinished",
    "EvaluationProgress",
    "EventHandler",
    "EventPayload",
    "ExecutionMode",
    "IterationFinished",
    "LifecycleState",
    "OptimizationEvent",
    "OptimizationProgress",
    "PartialResult",
    "SearchProgress",
    "SearchStopped",
    "StageEvent",
    "StateChanged",
    "freeze_event_value",
]

EVENT_SCHEMA_VERSION = 1

ExecutionMode = Literal["search", "run", "evaluate"]
LifecycleState = Literal[
    "VALIDATING",
    "SEARCHING",
    "EVALUATING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
]

_VALID_MODES = frozenset({"search", "run", "evaluate"})
_VALID_STATES = frozenset(
    {"VALIDATING", "SEARCHING", "EVALUATING", "SUCCEEDED", "FAILED", "CANCELLED"}
)


def _require_nonblank(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string, got {value!r}")
    return value


def _require_finite_non_negative(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    return float(value)


def freeze_event_value(value: Any) -> Any:
    """Recursively freeze mutable mappings and sequences for immutable event payloads."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): freeze_event_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_event_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze_event_value(v) for v in value)
    return value


@dataclass(frozen=True)
class StateChanged:
    """Lifecycle state transition payload."""

    previous: str | None
    error_code: str | None = None

    def __post_init__(self) -> None:
        if self.previous is not None and self.previous not in _VALID_STATES:
            raise ValueError(f"invalid previous state: {self.previous!r}")
        if self.error_code is not None:
            _require_nonblank("error_code", self.error_code)


@dataclass(frozen=True)
class CandidateValidated:
    """Full validation observation for the seed or an accepted candidate."""

    iteration: int
    candidate_id: str
    parent_ids: tuple[str, ...]
    validation_mean: float
    evaluated: int
    total: int

    def __post_init__(self) -> None:
        if type(self.iteration) is not int or self.iteration < 0:
            raise ValueError(f"iteration must be a non-negative int, got {self.iteration!r}")
        _require_nonblank("candidate_id", self.candidate_id)
        object.__setattr__(self, "parent_ids", tuple(str(p) for p in self.parent_ids))
        if (
            isinstance(self.validation_mean, bool)
            or not isinstance(self.validation_mean, (int, float))
            or not math.isfinite(float(self.validation_mean))
        ):
            raise ValueError(f"validation_mean must be a finite float, got {self.validation_mean!r}")
        object.__setattr__(self, "validation_mean", float(self.validation_mean))
        if type(self.evaluated) is not int or self.evaluated < 0:
            raise ValueError(f"evaluated must be a non-negative int, got {self.evaluated!r}")
        if type(self.total) is not int or self.total < 0:
            raise ValueError(f"total must be a non-negative int, got {self.total!r}")


@dataclass(frozen=True)
class IterationFinished:
    """Summary payload emitted when a GEPA search iteration closes."""

    iteration: int
    branch: str
    outcome: str
    parent_ids: tuple[str, ...] = ()
    candidate_id: str | None = None
    reason_code: str | None = None
    minibatch_old_sum: float | None = None
    minibatch_new_sum: float | None = None
    metric_calls: int | None = None

    def __post_init__(self) -> None:
        if type(self.iteration) is not int or self.iteration < 0:
            raise ValueError(f"iteration must be a non-negative int, got {self.iteration!r}")
        _require_nonblank("branch", self.branch)
        _require_nonblank("outcome", self.outcome)
        object.__setattr__(self, "parent_ids", tuple(str(p) for p in self.parent_ids))


@dataclass(frozen=True)
class SearchStopped:
    """Payload emitted only after search results are validated and sealed."""

    reason: str
    metric_calls: int
    candidate_count: int

    def __post_init__(self) -> None:
        _require_nonblank("reason", self.reason)
        if type(self.metric_calls) is not int or self.metric_calls < 0:
            raise ValueError(f"metric_calls must be a non-negative int, got {self.metric_calls!r}")
        if type(self.candidate_count) is not int or self.candidate_count < 0:
            raise ValueError(
                f"candidate_count must be a non-negative int, got {self.candidate_count!r}"
            )


@dataclass(frozen=True)
class EvaluationFinished:
    """Payload emitted after a single program evaluation report passes all checks."""

    search_run_id: str | None
    candidate_id: str
    total_count: int
    valid_count: int
    invalid_count: int
    mean_score: float

    def __post_init__(self) -> None:
        if self.search_run_id is not None:
            _require_nonblank("search_run_id", self.search_run_id)
        _require_nonblank("candidate_id", self.candidate_id)
        for field_name in ("total_count", "valid_count", "invalid_count"):
            val = getattr(self, field_name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{field_name} must be a non-negative int, got {val!r}")
        if (
            isinstance(self.mean_score, bool)
            or not isinstance(self.mean_score, (int, float))
            or not math.isfinite(float(self.mean_score))
        ):
            raise ValueError(f"mean_score must be a finite float, got {self.mean_score!r}")
        object.__setattr__(self, "mean_score", float(self.mean_score))


@dataclass(frozen=True)
class SearchProgress:
    """Immutable snapshot of search-phase progress."""

    iteration: int
    metric_calls: int | None
    max_metric_calls: int | None
    candidate_count: int
    best_validation_mean: float | None
    stop_reason: str | None


@dataclass(frozen=True)
class EvaluationProgress:
    """Immutable snapshot of standalone or post-search evaluation progress."""

    program_count: int
    completed_reports: int
    active_candidate_id: str | None
    completed_rows: int
    expected_rows: int


@dataclass(frozen=True)
class OptimizationProgress:
    """Full self-contained progress snapshot pushed via ``PROGRESS`` events."""

    run_id: str
    mode: ExecutionMode
    state: str
    elapsed_seconds: float
    stop_search_requested: bool
    cancel_requested: bool
    search: SearchProgress | None
    evaluation: EvaluationProgress | None
    runtime_statistics: RuntimeStatistics


@dataclass(frozen=True)
class StageEvent:
    """Immutable payload for auxiliary/advisory stage events emitted via ``context.emit``."""

    stage: str
    details: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _require_nonblank("stage", self.stage)
        frozen = freeze_event_value(dict(self.details))
        object.__setattr__(self, "details", frozen)


@dataclass(frozen=True)
class PartialResult:
    """Confirmed partial artifacts attached to ``ExecutionCancelled`` / ``ExecutionFailed``."""

    search: SearchResult | None = None
    completed_reports: tuple[Any, ...] = ()
    active_candidate_id: str | None = None
    completed_samples: int = 0
    expected_samples: int | None = None
    runtime_statistics: RuntimeStatistics = field(default_factory=RuntimeStatistics)

    def __post_init__(self) -> None:
        if isinstance(self.completed_reports, Sequence) and not isinstance(
            self.completed_reports, tuple
        ):
            object.__setattr__(self, "completed_reports", tuple(self.completed_reports))
        if type(self.completed_samples) is not int or self.completed_samples < 0:
            raise ValueError(
                f"completed_samples must be a non-negative int, got {self.completed_samples!r}"
            )
        if self.expected_samples is not None and (
            type(self.expected_samples) is not int or self.expected_samples < 0
        ):
            raise ValueError(
                f"expected_samples must be a non-negative int or None, got {self.expected_samples!r}"
            )
        if not isinstance(self.runtime_statistics, RuntimeStatistics):
            raise TypeError(
                f"runtime_statistics must be RuntimeStatistics, "
                f"got {type(self.runtime_statistics).__name__}"
            )


EventPayload = (
    StateChanged
    | CandidateValidated
    | IterationFinished
    | SearchStopped
    | EvaluationFinished
    | OptimizationProgress
    | StageEvent
)

_CANONICAL_PAYLOAD_TYPES: Mapping[str, type[Any]] = MappingProxyType(
    {
        "STATE_CHANGED": StateChanged,
        "CANDIDATE_VALIDATED": CandidateValidated,
        "ITERATION_FINISHED": IterationFinished,
        "SEARCH_STOPPED": SearchStopped,
        "EVALUATION_FINISHED": EvaluationFinished,
        "PROGRESS": OptimizationProgress,
    }
)


@dataclass(frozen=True)
class OptimizationEvent:
    """Versioned public execution event envelope."""

    schema_version: int
    run_id: str
    seq: int
    mode: ExecutionMode
    state: str
    elapsed_seconds: float
    kind: str
    payload: EventPayload

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError(
                f"schema_version must be a positive integer, got {self.schema_version!r}"
            )
        _require_nonblank("run_id", self.run_id)
        if type(self.seq) is not int or self.seq < 1:
            raise ValueError(f"seq must be a positive integer, got {self.seq!r}")
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {self.mode!r}")
        if self.state not in _VALID_STATES:
            raise ValueError(f"state must be one of {sorted(_VALID_STATES)}, got {self.state!r}")
        elapsed = _require_finite_non_negative("elapsed_seconds", self.elapsed_seconds)
        object.__setattr__(self, "elapsed_seconds", elapsed)
        _require_nonblank("kind", self.kind)
        expected_type = _CANONICAL_PAYLOAD_TYPES.get(self.kind)
        if expected_type is not None and not isinstance(self.payload, expected_type):
            raise TypeError(
                f"event kind {self.kind!r} requires payload of type "
                f"{expected_type.__name__}, got {type(self.payload).__name__}"
            )


@runtime_checkable
class EventHandler(Protocol):
    """Synchronous in-process callback receiving ``OptimizationEvent`` envelopes."""

    def __call__(self, event: OptimizationEvent) -> None: ...
