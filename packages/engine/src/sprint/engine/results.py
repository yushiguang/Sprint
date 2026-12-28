"""Public prediction records and search results."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import dspy


class PredictionStatus(StrEnum):
    VALID = "VALID"
    MISSING_LABEL = "MISSING_LABEL"
    INVALID_LABEL = "INVALID_LABEL"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    FORMAT_ERROR = "FORMAT_ERROR"


@dataclass(frozen=True)
class TargetSignal:
    profile_id: str
    probabilities: Mapping[str, float] | None = None
    confidence: float | None = None
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class PredictionInput:
    sample_id: str
    prediction: dspy.Prediction | None
    status: PredictionStatus
    signals: Mapping[str, TargetSignal] | None = None

    @classmethod
    def from_record(cls, record: "PredictionRecord", targets) -> "PredictionInput":
        """Reconstruct replay fields using the target-to-prediction mapping."""
        from ._evaluation import prediction_input_from_record

        return prediction_input_from_record(record, targets)


@dataclass(frozen=True)
class PredictionRecord:
    candidate_id: str
    sample_id: str
    entity_ids: Mapping[str, str]
    gold: Mapping[str, str]
    predicted: Mapping[str, str | None]
    status: PredictionStatus
    score: float
    target_scores: Mapping[str, float]
    call_ids: tuple[str, ...] = ()
    rationale: str | None = None
    signals: Mapping[str, TargetSignal] | None = None


@dataclass(frozen=True)
class RuntimeStatistics:
    task_requests: int = 0
    reflection_requests: int = 0
    attempts: tuple[Any, ...] = ()


@dataclass(frozen=True)
class SearchCandidate:
    candidate_id: str
    program: dspy.Module | None
    parent_ids: tuple[str, ...]
    validation_score: float | None
    objective_scores: Mapping[str, float]
    validation_sample_scores: Mapping[str, float]
    discovery_metric_calls: int | None
    program_id: str | None = None


@dataclass(frozen=True)
class SearchIterationRecord:
    iteration: int
    branch: str
    parent_ids: tuple[str, ...]
    minibatches: tuple[tuple[str, ...], ...]
    outcome: str
    candidate_id: str | None


@dataclass(frozen=True)
class SearchResult:
    run_id: str
    candidates: tuple[SearchCandidate, ...]
    baseline_id: str
    optimizer_best_id: str | None
    seed: int
    iterations: tuple[SearchIterationRecord, ...]
    statistics: Any
    runtime_statistics: RuntimeStatistics
    sample_sets: Any = None
    validation_records: Mapping[str, tuple[PredictionRecord, ...]] | None = None
    validation_dataset_version: str | None = None

    @property
    def baseline(self) -> SearchCandidate:
        return self.candidates[0]


@dataclass(frozen=True)
class EvaluationResult:
    reports: Mapping[str, Any]
    comparisons: Mapping[str, Any]


@dataclass(frozen=True)
class OptimizationResult:
    search: SearchResult
    evaluation: EvaluationResult
    runtime_statistics: RuntimeStatistics

    @property
    def sample_sets(self):
        return self.search.sample_sets
