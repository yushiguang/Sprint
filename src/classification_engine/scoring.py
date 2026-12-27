"""Classification scoring, score aggregation, and validation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import dspy

from ._contracts import ClassificationTarget
from .results import PredictionStatus

__all__ = [
    "AggregationContext",
    "ExactMatchScorer",
    "MatrixScorer",
    "PrimaryTargetAggregator",
    "ScoreAggregator",
    "Scorer",
    "ScoringContext",
    "ScoringResult",
    "WeightedAverageAggregator",
    "validate_scorer_output",
    "validate_unit_score",
]


def _is_nonblank_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_unit_score(value: Any, *, source: str = "score") -> float:
    """Validate that a score is a finite real number in ``[0.0, 1.0]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source} must be a real number in [0, 1], got {value!r}")
    score = float(value)
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise ValueError(f"{source} must be finite and within [0, 1], got {value!r}")
    return score


def validate_scorer_output(
    value: Any,
    *,
    gold_label: str,
    predicted_label: str,
    source: str = "scorer",
) -> float:
    """Validate a per-target scorer return value against the classification score contract."""
    score = validate_unit_score(value, source=source)
    if gold_label == predicted_label:
        if score != 1.0:
            raise ValueError(
                f"{source} must return 1.0 for exact match ({gold_label!r}), got {score!r}"
            )
    elif not (score < 1.0):
        raise ValueError(
            f"{source} must return strictly less than 1.0 for mismatch "
            f"({gold_label!r} -> {predicted_label!r}), got {score!r}"
        )
    return score


@dataclass(frozen=True)
class ScoringContext:
    """Input passed to a per-target ``Scorer`` for one valid prediction."""

    example: dspy.Example
    prediction: dspy.Prediction
    target: ClassificationTarget
    gold_label: str
    predicted_label: str


@runtime_checkable
class Scorer(Protocol):
    """Protocol for single-target classification scorers."""

    def __call__(self, context: ScoringContext) -> float: ...


@dataclass(frozen=True)
class ExactMatchScorer:
    """Default scorer returning 1.0 for an exact label match and 0.0 otherwise."""

    def __call__(self, context: ScoringContext) -> float:
        return 1.0 if context.gold_label == context.predicted_label else 0.0


@dataclass(frozen=True)
class MatrixScorer:
    """Lookup scorer parameterized by a ``gold -> predicted -> utility`` matrix."""

    matrix: Mapping[str, Mapping[str, float]]

    def __post_init__(self) -> None:
        if not isinstance(self.matrix, Mapping) or not self.matrix:
            raise ValueError("MatrixScorer.matrix must be a nonempty mapping")

        row_keys = list(self.matrix.keys())
        if not all(_is_nonblank_str(key) for key in row_keys):
            raise ValueError("MatrixScorer.matrix row keys must be nonblank strings")
        expected_keys = set(row_keys)

        frozen_rows: dict[str, Mapping[str, float]] = {}
        for gold_label, row in self.matrix.items():
            if not isinstance(row, Mapping):
                raise ValueError(
                    f"MatrixScorer.matrix row for {gold_label!r} must be a mapping"
                )
            if set(row.keys()) != expected_keys:
                missing = sorted(expected_keys - set(row.keys()))
                extra = sorted(set(row.keys()) - expected_keys)
                raise ValueError(
                    f"MatrixScorer.matrix row for {gold_label!r} must cover the exact "
                    f"label set (missing={missing}, extra={extra})"
                )
            frozen_row: dict[str, float] = {}
            for pred_label, raw_value in row.items():
                score = validate_scorer_output(
                    raw_value,
                    gold_label=gold_label,
                    predicted_label=pred_label,
                    source=f"MatrixScorer.matrix[{gold_label!r}][{pred_label!r}]",
                )
                frozen_row[pred_label] = score
            frozen_rows[gold_label] = MappingProxyType(frozen_row)

        object.__setattr__(self, "matrix", MappingProxyType(frozen_rows))

    def validate_for_target(self, target: ClassificationTarget) -> None:
        """Verify that matrix rows and columns exactly match ``target.labels``."""
        expected = set(target.labels)
        actual = set(self.matrix.keys())
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"MatrixScorer for target {target.name!r} does not match target labels "
                f"(missing={missing}, extra={extra})"
            )

    def __call__(self, context: ScoringContext) -> float:
        try:
            return self.matrix[context.gold_label][context.predicted_label]
        except KeyError as exc:
            raise ValueError(
                f"MatrixScorer missing entry for target {context.target.name!r}: "
                f"({context.gold_label!r}, {context.predicted_label!r})"
            ) from exc


@dataclass(frozen=True)
class AggregationContext:
    """Input passed to a ``ScoreAggregator`` once all targets have valid scores."""

    example: dspy.Example
    prediction: dspy.Prediction
    scores: Mapping[str, float]


@runtime_checkable
class ScoreAggregator(Protocol):
    """Protocol for combining per-target scores into a single scalar in ``[0, 1]``."""

    def __call__(self, context: AggregationContext) -> float: ...


@dataclass(frozen=True)
class PrimaryTargetAggregator:
    """Aggregator that selects the score of one designated primary target."""

    target: str

    def __post_init__(self) -> None:
        if not _is_nonblank_str(self.target):
            raise ValueError("PrimaryTargetAggregator.target must be a nonblank string")

    def validate_targets(self, targets: Sequence[ClassificationTarget]) -> None:
        names = {t.name for t in targets}
        if self.target not in names:
            raise ValueError(
                f"PrimaryTargetAggregator target {self.target!r} not in targets {sorted(names)}"
            )

    def __call__(self, context: AggregationContext) -> float:
        if self.target not in context.scores:
            raise ValueError(
                f"PrimaryTargetAggregator missing score for target {self.target!r}"
            )
        return validate_unit_score(
            context.scores[self.target],
            source=f"PrimaryTargetAggregator({self.target!r})",
        )


@dataclass(frozen=True)
class WeightedAverageAggregator:
    """Aggregator computing a weighted mean across all targets."""

    weights: Mapping[str, float]
    _total_weight: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.weights, Mapping) or not self.weights:
            raise ValueError("WeightedAverageAggregator.weights must be a nonempty mapping")

        frozen_weights: dict[str, float] = {}
        total = 0.0
        for name, raw_weight in self.weights.items():
            if not _is_nonblank_str(name):
                raise ValueError("WeightedAverageAggregator weight keys must be nonblank strings")
            if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
                raise ValueError(
                    f"Weight for target {name!r} must be a real number, got {raw_weight!r}"
                )
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"Weight for target {name!r} must be finite and nonnegative, got {raw_weight!r}"
                )
            frozen_weights[name] = weight
            total += weight

        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("WeightedAverageAggregator total weight must be finite and positive")

        object.__setattr__(self, "weights", MappingProxyType(frozen_weights))
        object.__setattr__(self, "_total_weight", total)

    @property
    def normalized_weights(self) -> Mapping[str, float]:
        return MappingProxyType({k: v / self._total_weight for k, v in self.weights.items()})

    def validate_targets(self, targets: Sequence[ClassificationTarget]) -> None:
        expected = {t.name for t in targets}
        actual = set(self.weights.keys())
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"WeightedAverageAggregator weights must align with targets "
                f"(missing={missing}, extra={extra})"
            )

    def __call__(self, context: AggregationContext) -> float:
        expected = set(self.weights.keys())
        missing = sorted(expected - set(context.scores.keys()))
        if missing:
            raise ValueError(
                f"WeightedAverageAggregator missing target scores: {missing}"
            )
        weighted_sum = 0.0
        for name, weight in self.weights.items():
            score = validate_unit_score(
                context.scores[name],
                source=f"WeightedAverageAggregator score[{name!r}]",
            )
            weighted_sum += weight * score
        return validate_unit_score(
            weighted_sum / self._total_weight, source="WeightedAverageAggregator"
        )


@dataclass(frozen=True)
class ScoringResult:
    """Decomposed scoring output for a single sample evaluation."""

    score: float
    target_scores: Mapping[str, float]
    status: PredictionStatus
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, PredictionStatus):
            raise ValueError(f"Invalid prediction status: {self.status!r}")
        score = validate_unit_score(self.score, source="ScoringResult.score")
        frozen_scores = MappingProxyType(
            {
                name: validate_unit_score(val, source=f"ScoringResult.target_scores[{name!r}]")
                for name, val in self.target_scores.items()
            }
        )
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "target_scores", frozen_scores)

    @property
    def valid(self) -> bool:
        return self.status == PredictionStatus.VALID
