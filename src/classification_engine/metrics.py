"""Evaluation metrics, objectives, reports, prediction batching, and report comparison."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

import dspy

from ._contracts import ClassificationTarget, EvaluationDataset
from ._persistence import Codec
from .results import PredictionRecord, PredictionStatus, RuntimeStatistics
from .scoring import ScoringResult

__all__ = [
    "F1",
    "Accuracy",
    "BusinessUtility",
    "EvaluationAccumulator",
    "EvaluationComparison",
    "EvaluationMetric",
    "EvaluationReport",
    "EvaluationStatistics",
    "LabelMetrics",
    "MacroF1",
    "ObjectiveContext",
    "ObjectiveMetric",
    "Precision",
    "PredictionBatch",
    "PredictionSink",
    "Recall",
    "TargetMetrics",
    "ValidOutputRate",
    "compare_reports",
    "records_digest",
]


def _is_nonblank_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _opt_float_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _delta(new: float | None, old: float | None) -> float | None:
    if new is None or old is None:
        return None
    return new - old


def _resolve_target_ref(
    target: ClassificationTarget | str,
    *,
    owner: str,
) -> tuple[str, ClassificationTarget | None]:
    if isinstance(target, ClassificationTarget):
        return target.name, target
    if _is_nonblank_str(target):
        return target, None
    raise ValueError(f"{owner} target must be a ClassificationTarget or nonblank string")


def _extract_gold_label(
    context: ObjectiveContext,
    target_name: str,
    target_obj: ClassificationTarget | None,
) -> str:
    if context.record is not None:
        return context.record.gold[target_name]
    field = target_obj.gold_field if target_obj is not None else "label"
    if field not in context.example:
        raise ValueError(
            f"ObjectiveContext.example missing gold field {field!r} for target {target_name!r}"
        )
    value = context.example[field]
    if not isinstance(value, str):
        raise TypeError(
            f"ObjectiveContext.example gold field {field!r} must be a string, got {value!r}"
        )
    return value


def _extract_predicted_label(
    context: ObjectiveContext,
    target_name: str,
    target_obj: ClassificationTarget | None,
) -> str | None:
    if context.record is not None:
        return context.record.predicted[target_name]
    if context.prediction is None:
        return None
    field = target_obj.prediction_field if target_obj is not None else "label"
    if field not in context.prediction:
        return None
    value = context.prediction[field]
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class LabelMetrics:
    """Per-label classification counts and precision/recall/F1 metrics."""

    precision: float | None
    recall: float | None
    f1: float | None
    support: int
    predicted_count: int
    tp: int
    fp: int
    fn: int


@dataclass(frozen=True)
class TargetMetrics:
    """Aggregated evaluation metrics for a single classification target."""

    accuracy: float
    macro_f1: float | None
    mean_score: float
    confusion_matrix: Mapping[str, Mapping[str, int]]
    invalid_by_gold: Mapping[str, int]
    label_metrics: Mapping[str, LabelMetrics]


@dataclass(frozen=True)
class EvaluationStatistics:
    """Finalized dataset-level statistics supplied to ``EvaluationMetric.compute``."""

    total_count: int
    valid_count: int
    invalid_count: int
    valid_output_rate: float
    mean_score: float
    exact_match_accuracy: float
    targets: Mapping[str, TargetMetrics]
    records: tuple[PredictionRecord, ...] | None = None


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation report for one program or replay over one dataset split."""

    run_id: str
    search_run_id: str | None
    candidate_id: str
    prediction_source: Literal["program", "replay"]
    dataset_version: str | None
    split: str
    total_count: int
    valid_count: int
    invalid_count: int
    valid_output_rate: float
    mean_score: float
    exact_match_accuracy: float
    targets: Mapping[str, TargetMetrics]
    custom_metrics: Mapping[str, float | None]
    runtime_statistics: RuntimeStatistics
    records: tuple[PredictionRecord, ...] | None
    records_digest: str | None = None


@dataclass(frozen=True)
class EvaluationComparison:
    """Sample-aligned comparison between a baseline report and a candidate report."""

    baseline: tuple[str, str]
    candidate: tuple[str, str]
    both_correct: int
    fixed: int
    regressed: int
    both_wrong: int
    mean_score_delta: float
    metric_deltas: Mapping[tuple[str, ...], float | None]


@dataclass(frozen=True)
class PredictionBatch:
    """Immutable ordered batch of prediction records delivered to a ``PredictionSink``."""

    run_id: str
    search_run_id: str | None
    candidate_id: str
    dataset_version: str | None
    split: str
    batch_index: int
    records: tuple[PredictionRecord, ...]


@runtime_checkable
class PredictionSink(Protocol):
    """Synchronous confirmed batch delivery target for evaluation prediction records."""

    def write(self, batch: PredictionBatch) -> None: ...


@dataclass(frozen=True)
class ObjectiveContext:
    """Per-sample context passed to ``ObjectiveMetric.contribution``."""

    example: dspy.Example
    prediction: dspy.Prediction | None
    scoring_result: ScoringResult
    record: PredictionRecord | None = None


@runtime_checkable
class EvaluationMetric(Protocol):
    """Metric computable from finalized dataset-level ``EvaluationStatistics``."""

    @property
    def name(self) -> str: ...

    def compute(self, statistics: EvaluationStatistics) -> float | None: ...


@runtime_checkable
class ObjectiveMetric(EvaluationMetric, Protocol):
    """Metric supporting both full-report ``compute`` and per-sample ``contribution``."""

    def contribution(self, context: ObjectiveContext) -> float | None: ...


def _record_entry_digest(record: PredictionRecord, codec: Codec) -> str:
    encoded = codec.encode(record)
    payload = json.dumps(
        encoded,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _combine_record_digests(entries: Mapping[str, str]) -> str:
    ordered = [[sid, entries[sid]] for sid in sorted(entries)]
    payload = json.dumps(
        ordered,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def records_digest(records: Iterable[PredictionRecord]) -> str:
    """Compute a deterministic, order-independent SHA-256 digest over ``PredictionRecord``s."""
    codec = Codec()
    entries: dict[str, str] = {}
    for record in records:
        if not isinstance(record, PredictionRecord):
            raise TypeError(
                f"records_digest expects PredictionRecord instances, got {type(record).__name__}"
            )
        if not _is_nonblank_str(record.sample_id):
            raise ValueError("PredictionRecord.sample_id must be a nonblank string")
        if record.sample_id in entries:
            raise ValueError(f"duplicate sample_id in records_digest: {record.sample_id!r}")
        entries[record.sample_id] = _record_entry_digest(record, codec)
    return _combine_record_digests(entries)


class EvaluationAccumulator:
    """Incremental accumulator building ``EvaluationStatistics`` across batches."""

    def __init__(self, targets: Sequence[ClassificationTarget]) -> None:
        if not targets:
            raise ValueError("EvaluationAccumulator requires at least one target")
        target_tuple = tuple(targets)
        seen: set[str] = set()
        for target in target_tuple:
            if not isinstance(target, ClassificationTarget):
                raise TypeError("targets must contain ClassificationTarget instances")
            if target.name in seen:
                raise ValueError(f"duplicate target name: {target.name!r}")
            seen.add(target.name)

        self._targets = target_tuple
        self._target_names = frozenset(seen)
        self._labels_by_target = {t.name: frozenset(t.labels) for t in target_tuple}

        self.total_count = 0
        self.valid_count = 0
        self.invalid_count = 0
        self.exact_match_count = 0
        self._score_sum = 0.0
        self._target_score_sum: dict[str, float] = {t.name: 0.0 for t in target_tuple}
        self._confusion: dict[str, dict[str, dict[str, int]]] = {
            t.name: {g: {p: 0 for p in t.labels} for g in t.labels}
            for t in target_tuple
        }
        self._invalid_by_gold: dict[str, dict[str, int]] = {
            t.name: {g: 0 for g in t.labels}
            for t in target_tuple
        }
        self._codec = Codec()
        self._record_digests: dict[str, str] = {}

    def add(self, record: PredictionRecord) -> None:
        if not isinstance(record, PredictionRecord):
            raise TypeError(f"expected PredictionRecord, got {type(record).__name__}")
        if set(record.gold.keys()) != self._target_names:
            raise ValueError(
                f"record gold keys {sorted(record.gold.keys())} do not match targets "
                f"{sorted(self._target_names)}"
            )
        if set(record.predicted.keys()) != self._target_names:
            raise ValueError(
                f"record predicted keys {sorted(record.predicted.keys())} do not match targets "
                f"{sorted(self._target_names)}"
            )
        if set(record.target_scores.keys()) != self._target_names:
            raise ValueError(
                f"record target_scores keys {sorted(record.target_scores.keys())} do not match "
                f"targets {sorted(self._target_names)}"
            )
        if not isinstance(record.status, PredictionStatus):
            raise TypeError(f"invalid record status: {record.status!r}")

        for target in self._targets:
            gold_label = record.gold[target.name]
            if gold_label not in self._labels_by_target[target.name]:
                raise ValueError(
                    f"unknown gold label {gold_label!r} for target {target.name!r}"
                )

        if _is_nonblank_str(record.sample_id):
            if record.sample_id in self._record_digests:
                raise ValueError(
                    f"duplicate sample_id in EvaluationAccumulator: {record.sample_id!r}"
                )
            self._record_digests[record.sample_id] = _record_entry_digest(record, self._codec)

        self.total_count += 1
        self._score_sum += record.score

        if record.status == PredictionStatus.VALID:
            self.valid_count += 1
            all_correct = True
            for target in self._targets:
                gold_label = record.gold[target.name]
                pred_label = record.predicted[target.name]
                if pred_label is None or pred_label not in self._labels_by_target[target.name]:
                    raise ValueError(
                        f"VALID record {record.sample_id!r} has invalid prediction "
                        f"{pred_label!r} for target {target.name!r}"
                    )
                self._confusion[target.name][gold_label][pred_label] += 1
                self._target_score_sum[target.name] += record.target_scores[target.name]
                if pred_label != gold_label:
                    all_correct = False
            if all_correct:
                self.exact_match_count += 1
        else:
            self.invalid_count += 1
            for target in self._targets:
                gold_label = record.gold[target.name]
                self._invalid_by_gold[target.name][gold_label] += 1
                self._target_score_sum[target.name] += record.target_scores[target.name]

    def update(self, records: Iterable[PredictionRecord]) -> None:
        for record in records:
            self.add(record)

    def records_digest(self) -> str:
        if self.total_count <= 0 or len(self._record_digests) != self.total_count:
            raise ValueError(
                "cannot compute records_digest without unique nonblank sample_id on every record"
            )
        return _combine_record_digests(self._record_digests)

    def finalize(
        self,
        *,
        records: tuple[PredictionRecord, ...] | None = None,
    ) -> EvaluationStatistics:
        if self.total_count <= 0:
            raise ValueError("cannot finalize EvaluationStatistics with zero records")

        target_metrics: dict[str, TargetMetrics] = {}
        for target in self._targets:
            cm = self._confusion[target.name]
            invalid = self._invalid_by_gold[target.name]

            label_metrics: dict[str, LabelMetrics] = {}
            correct = 0
            for label in target.labels:
                tp = cm[label][label]
                correct += tp
                predicted_count = sum(cm[g][label] for g in target.labels)
                support = sum(cm[label][p] for p in target.labels) + invalid[label]
                fp = predicted_count - tp
                fn = support - tp
                precision = _ratio(tp, predicted_count)
                recall = _ratio(tp, support)
                f1 = _ratio(2 * tp, support + predicted_count)
                label_metrics[label] = LabelMetrics(
                    precision=precision,
                    recall=recall,
                    f1=f1,
                    support=support,
                    predicted_count=predicted_count,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                )

            if all(lm.support > 0 for lm in label_metrics.values()):
                f1_values = [lm.f1 for lm in label_metrics.values()]
                macro_f1: float | None = (
                    sum(v for v in f1_values if v is not None) / len(target.labels)
                )
            else:
                macro_f1 = None

            frozen_cm = MappingProxyType(
                {g: MappingProxyType(dict(cm[g])) for g in target.labels}
            )
            frozen_invalid = MappingProxyType(dict(invalid))
            frozen_labels = MappingProxyType(label_metrics)

            target_metrics[target.name] = TargetMetrics(
                accuracy=correct / self.total_count,
                macro_f1=macro_f1,
                mean_score=self._target_score_sum[target.name] / self.total_count,
                confusion_matrix=frozen_cm,
                invalid_by_gold=frozen_invalid,
                label_metrics=frozen_labels,
            )

        return EvaluationStatistics(
            total_count=self.total_count,
            valid_count=self.valid_count,
            invalid_count=self.invalid_count,
            valid_output_rate=self.valid_count / self.total_count,
            mean_score=self._score_sum / self.total_count,
            exact_match_accuracy=self.exact_match_count / self.total_count,
            targets=MappingProxyType(target_metrics),
            records=records,
        )


@dataclass(frozen=True)
class Accuracy:
    """Target-level accuracy objective and evaluation metric."""

    target: ClassificationTarget | str
    _target_name: str = field(init=False, repr=False, compare=False)
    _target_obj: ClassificationTarget | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        name, target_obj = _resolve_target_ref(self.target, owner="Accuracy")
        object.__setattr__(self, "_target_name", name)
        object.__setattr__(self, "_target_obj", target_obj)

    @property
    def target_name(self) -> str:
        return self._target_name

    @property
    def name(self) -> str:
        return f"accuracy:{self.target_name}"

    def validate_targets(self, targets_by_name: Mapping[str, ClassificationTarget]) -> None:
        if self.target_name not in targets_by_name:
            raise ValueError(
                f"Accuracy references unknown target {self.target_name!r}; "
                f"available targets: {sorted(targets_by_name)}"
            )
        if self._target_obj is not None and (
            targets_by_name[self.target_name].labels != self._target_obj.labels
        ):
            raise ValueError(
                f"Accuracy target {self.target_name!r} labels do not match task target"
            )

    def contribution(self, context: ObjectiveContext) -> float | None:
        if not context.scoring_result.valid:
            return 0.0
        gold = _extract_gold_label(context, self.target_name, self._target_obj)
        pred = _extract_predicted_label(context, self.target_name, self._target_obj)
        return 1.0 if pred == gold else 0.0

    def compute(self, statistics: EvaluationStatistics) -> float | None:
        return statistics.targets[self.target_name].accuracy


@dataclass(frozen=True)
class Precision:
    """Per-label precision objective and evaluation metric."""

    target: ClassificationTarget | str
    label: str
    _target_name: str = field(init=False, repr=False, compare=False)
    _target_obj: ClassificationTarget | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        name, target_obj = _resolve_target_ref(self.target, owner="Precision")
        if not _is_nonblank_str(self.label):
            raise ValueError("Precision.label must be a nonblank string")
        if target_obj is not None and self.label not in target_obj.labels:
            raise ValueError(
                f"Precision label {self.label!r} not in target {name!r} labels {target_obj.labels}"
            )
        object.__setattr__(self, "_target_name", name)
        object.__setattr__(self, "_target_obj", target_obj)

    @property
    def target_name(self) -> str:
        return self._target_name

    @property
    def name(self) -> str:
        return f"precision:{self.target_name}:{self.label}"

    def validate_targets(self, targets_by_name: Mapping[str, ClassificationTarget]) -> None:
        if self.target_name not in targets_by_name:
            raise ValueError(
                f"Precision references unknown target {self.target_name!r}; "
                f"available targets: {sorted(targets_by_name)}"
            )
        target = targets_by_name[self.target_name]
        if self.label not in target.labels:
            raise ValueError(
                f"Precision label {self.label!r} not in target {self.target_name!r} "
                f"labels {target.labels}"
            )

    def contribution(self, context: ObjectiveContext) -> float | None:
        if not context.scoring_result.valid:
            return None
        pred = _extract_predicted_label(context, self.target_name, self._target_obj)
        if pred != self.label:
            return None
        gold = _extract_gold_label(context, self.target_name, self._target_obj)
        return 1.0 if gold == self.label else 0.0

    def compute(self, statistics: EvaluationStatistics) -> float | None:
        return statistics.targets[self.target_name].label_metrics[self.label].precision


@dataclass(frozen=True)
class Recall:
    """Per-label recall objective and evaluation metric."""

    target: ClassificationTarget | str
    label: str
    _target_name: str = field(init=False, repr=False, compare=False)
    _target_obj: ClassificationTarget | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        name, target_obj = _resolve_target_ref(self.target, owner="Recall")
        if not _is_nonblank_str(self.label):
            raise ValueError("Recall.label must be a nonblank string")
        if target_obj is not None and self.label not in target_obj.labels:
            raise ValueError(
                f"Recall label {self.label!r} not in target {name!r} labels {target_obj.labels}"
            )
        object.__setattr__(self, "_target_name", name)
        object.__setattr__(self, "_target_obj", target_obj)

    @property
    def target_name(self) -> str:
        return self._target_name

    @property
    def name(self) -> str:
        return f"recall:{self.target_name}:{self.label}"

    def validate_targets(self, targets_by_name: Mapping[str, ClassificationTarget]) -> None:
        if self.target_name not in targets_by_name:
            raise ValueError(
                f"Recall references unknown target {self.target_name!r}; "
                f"available targets: {sorted(targets_by_name)}"
            )
        target = targets_by_name[self.target_name]
        if self.label not in target.labels:
            raise ValueError(
                f"Recall label {self.label!r} not in target {self.target_name!r} "
                f"labels {target.labels}"
            )

    def contribution(self, context: ObjectiveContext) -> float | None:
        gold = _extract_gold_label(context, self.target_name, self._target_obj)
        if gold != self.label:
            return None
        if not context.scoring_result.valid:
            return 0.0
        pred = _extract_predicted_label(context, self.target_name, self._target_obj)
        return 1.0 if pred == self.label else 0.0

    def compute(self, statistics: EvaluationStatistics) -> float | None:
        return statistics.targets[self.target_name].label_metrics[self.label].recall


@dataclass(frozen=True)
class F1:
    """Per-label F1 evaluation metric (report-only; not an ``ObjectiveMetric``)."""

    target: ClassificationTarget | str
    label: str
    _target_name: str = field(init=False, repr=False, compare=False)
    _target_obj: ClassificationTarget | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        name, target_obj = _resolve_target_ref(self.target, owner="F1")
        if not _is_nonblank_str(self.label):
            raise ValueError("F1.label must be a nonblank string")
        if target_obj is not None and self.label not in target_obj.labels:
            raise ValueError(
                f"F1 label {self.label!r} not in target {name!r} labels {target_obj.labels}"
            )
        object.__setattr__(self, "_target_name", name)
        object.__setattr__(self, "_target_obj", target_obj)

    @property
    def target_name(self) -> str:
        return self._target_name

    @property
    def name(self) -> str:
        return f"f1:{self.target_name}:{self.label}"

    def validate_targets(self, targets_by_name: Mapping[str, ClassificationTarget]) -> None:
        if self.target_name not in targets_by_name:
            raise ValueError(
                f"F1 references unknown target {self.target_name!r}; "
                f"available targets: {sorted(targets_by_name)}"
            )
        target = targets_by_name[self.target_name]
        if self.label not in target.labels:
            raise ValueError(
                f"F1 label {self.label!r} not in target {self.target_name!r} "
                f"labels {target.labels}"
            )

    def compute(self, statistics: EvaluationStatistics) -> float | None:
        return statistics.targets[self.target_name].label_metrics[self.label].f1


@dataclass(frozen=True)
class MacroF1:
    """Target-level Macro-F1 evaluation metric (report-only; not an ``ObjectiveMetric``)."""

    target: ClassificationTarget | str
    _target_name: str = field(init=False, repr=False, compare=False)
    _target_obj: ClassificationTarget | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        name, target_obj = _resolve_target_ref(self.target, owner="MacroF1")
        object.__setattr__(self, "_target_name", name)
        object.__setattr__(self, "_target_obj", target_obj)

    @property
    def target_name(self) -> str:
        return self._target_name

    @property
    def name(self) -> str:
        return f"macro_f1:{self.target_name}"

    def validate_targets(self, targets_by_name: Mapping[str, ClassificationTarget]) -> None:
        if self.target_name not in targets_by_name:
            raise ValueError(
                f"MacroF1 references unknown target {self.target_name!r}; "
                f"available targets: {sorted(targets_by_name)}"
            )
        if self._target_obj is not None and (
            targets_by_name[self.target_name].labels != self._target_obj.labels
        ):
            raise ValueError(
                f"MacroF1 target {self.target_name!r} labels do not match task target"
            )

    def compute(self, statistics: EvaluationStatistics) -> float | None:
        return statistics.targets[self.target_name].macro_f1


@dataclass(frozen=True)
class BusinessUtility:
    """Program-level aggregated utility score objective and evaluation metric."""

    @property
    def name(self) -> str:
        return "business_utility"

    def contribution(self, context: ObjectiveContext) -> float | None:
        return float(context.scoring_result.score)

    def compute(self, statistics: EvaluationStatistics) -> float | None:
        return statistics.mean_score


@dataclass(frozen=True)
class ValidOutputRate:
    """Program-level valid output rate objective and evaluation metric."""

    @property
    def name(self) -> str:
        return "valid_output_rate"

    def contribution(self, context: ObjectiveContext) -> float | None:
        return 1.0 if context.scoring_result.valid else 0.0

    def compute(self, statistics: EvaluationStatistics) -> float | None:
        return statistics.valid_output_rate


def _is_exact_match(record: PredictionRecord) -> bool:
    return record.status == PredictionStatus.VALID and all(
        record.predicted[name] == gold_label
        for name, gold_label in record.gold.items()
    )


def _validate_and_align_report_records(
    *,
    role: str,
    report: EvaluationReport,
    records: Iterable[PredictionRecord] | None,
    expected_ids: tuple[str, ...],
    expected_examples: Mapping[str, dspy.Example],
    synthetic_targets: tuple[ClassificationTarget, ...],
    explicit_targets: Mapping[str, ClassificationTarget] | None,
) -> dict[str, PredictionRecord]:
    raw_records = report.records if records is None else tuple(records)
    if raw_records is None:
        raise ValueError(
            f"{role} records are required when {role}_report.records is None"
        )

    target_names = set(report.targets.keys())
    labels_by_target = {
        name: set(tm.label_metrics.keys())
        for name, tm in report.targets.items()
    }

    aligned: dict[str, PredictionRecord] = {}
    accumulator = EvaluationAccumulator(synthetic_targets)

    for rec in raw_records:
        if not isinstance(rec, PredictionRecord):
            raise TypeError(
                f"{role} records must contain PredictionRecord instances, "
                f"got {type(rec).__name__}"
            )
        if rec.candidate_id != report.candidate_id:
            raise ValueError(
                f"{role} record for sample {rec.sample_id!r} has candidate_id "
                f"{rec.candidate_id!r}, expected {report.candidate_id!r}"
            )
        if not _is_nonblank_str(rec.sample_id):
            raise ValueError(f"{role} record has missing or blank sample_id")
        if rec.sample_id in aligned:
            raise ValueError(f"{role} records contain duplicate sample_id: {rec.sample_id!r}")
        if rec.sample_id not in expected_examples:
            raise ValueError(
                f"{role} records contain unexpected sample_id not in dataset: {rec.sample_id!r}"
            )
        if not isinstance(rec.status, PredictionStatus):
            raise TypeError(
                f"{role} record {rec.sample_id!r} has invalid status: {rec.status!r}"
            )
        if set(rec.gold.keys()) != target_names:
            raise ValueError(
                f"{role} record {rec.sample_id!r} gold keys do not match report targets"
            )
        if set(rec.predicted.keys()) != target_names:
            raise ValueError(
                f"{role} record {rec.sample_id!r} predicted keys do not match report targets"
            )
        if set(rec.target_scores.keys()) != target_names:
            raise ValueError(
                f"{role} record {rec.sample_id!r} target_scores keys do not match report targets"
            )

        example = expected_examples[rec.sample_id]
        for t_name in target_names:
            valid_labels = labels_by_target[t_name]
            gold_val = rec.gold[t_name]
            if gold_val not in valid_labels:
                raise ValueError(
                    f"{role} record {rec.sample_id!r} has unknown gold label {gold_val!r} "
                    f"for target {t_name!r}"
                )
            pred_val = rec.predicted[t_name]
            if pred_val is not None and pred_val not in valid_labels:
                raise ValueError(
                    f"{role} record {rec.sample_id!r} has unnormalized predicted label "
                    f"{pred_val!r} for target {t_name!r}"
                )
            if explicit_targets is not None:
                gold_field = explicit_targets[t_name].gold_field
                if gold_field not in example or example[gold_field] != gold_val:
                    raise ValueError(
                        f"{role} record {rec.sample_id!r} gold {gold_val!r} for target "
                        f"{t_name!r} does not match dataset field {gold_field!r}"
                    )
            else:
                resolved_field: str | None = None
                if t_name in example and isinstance(example[t_name], str):
                    resolved_field = t_name
                elif (
                    len(target_names) == 1
                    and "label" in example
                    and isinstance(example["label"], str)
                ):
                    resolved_field = "label"
                if resolved_field is None:
                    raise ValueError(
                        f"cannot resolve dataset gold field for target {t_name!r} on sample "
                        f"{rec.sample_id!r}; pass explicit targets= to compare_reports"
                    )
                if example[resolved_field] != gold_val:
                    raise ValueError(
                        f"{role} record {rec.sample_id!r} gold {gold_val!r} does not "
                        f"match dataset field {resolved_field!r}={example[resolved_field]!r}"
                    )

        all_valid_preds = all(rec.predicted[t_name] is not None for t_name in target_names)
        if (rec.status == PredictionStatus.VALID) != all_valid_preds:
            raise ValueError(
                f"{role} record {rec.sample_id!r} status {rec.status!r} is inconsistent "
                f"with predicted labels {dict(rec.predicted)!r}"
            )
        if rec.status != PredictionStatus.VALID and (
            rec.score != 0.0
            or any(rec.target_scores[t_name] != 0.0 for t_name in target_names)
        ):
            raise ValueError(
                f"{role} invalid record {rec.sample_id!r} must have zero score and "
                f"zero target_scores"
            )

        aligned[rec.sample_id] = rec
        accumulator.add(rec)

    expected_set = set(expected_ids)
    actual_set = set(aligned.keys())
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        raise ValueError(
            f"{role} records do not match dataset sample_id coverage "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )

    if report.records_digest is not None:
        if not _is_nonblank_str(report.records_digest):
            raise ValueError(
                f"{role} report has invalid records_digest: {report.records_digest!r}"
            )
        actual_digest = accumulator.records_digest()
        if actual_digest != report.records_digest:
            raise ValueError(
                f"{role} records_digest mismatch: report={report.records_digest!r}, "
                f"records={actual_digest!r}"
            )

    recomputed = accumulator.finalize()
    _verify_summary_matches(role=role, report=report, recomputed=recomputed)
    return aligned


def _verify_summary_matches(
    *,
    role: str,
    report: EvaluationReport,
    recomputed: EvaluationStatistics,
) -> None:
    if (
        report.total_count != recomputed.total_count
        or report.valid_count != recomputed.valid_count
        or report.invalid_count != recomputed.invalid_count
    ):
        raise ValueError(
            f"{role} report counts ({report.total_count}, {report.valid_count}, "
            f"{report.invalid_count}) do not match records "
            f"({recomputed.total_count}, {recomputed.valid_count}, {recomputed.invalid_count})"
        )
    if not _opt_float_close(report.valid_output_rate, recomputed.valid_output_rate):
        raise ValueError(f"{role} report valid_output_rate does not match records")
    if not _opt_float_close(report.mean_score, recomputed.mean_score):
        raise ValueError(f"{role} report mean_score does not match records")
    if not _opt_float_close(report.exact_match_accuracy, recomputed.exact_match_accuracy):
        raise ValueError(f"{role} report exact_match_accuracy does not match records")

    for t_name, expected_tm in recomputed.targets.items():
        actual_tm = report.targets[t_name]
        expected_labels = set(expected_tm.label_metrics.keys())

        if set(actual_tm.invalid_by_gold.keys()) != expected_labels:
            raise ValueError(
                f"{role} report target {t_name!r} invalid_by_gold keys do not match labels"
            )
        if set(actual_tm.confusion_matrix.keys()) != expected_labels:
            raise ValueError(
                f"{role} report target {t_name!r} confusion_matrix rows do not match labels"
            )
        for g in expected_labels:
            if actual_tm.invalid_by_gold[g] != expected_tm.invalid_by_gold[g]:
                raise ValueError(
                    f"{role} report target {t_name!r} invalid_by_gold[{g!r}] does not match records"
                )
            if set(actual_tm.confusion_matrix[g].keys()) != expected_labels:
                raise ValueError(
                    f"{role} report target {t_name!r} confusion_matrix row {g!r} keys mismatch"
                )
            for p in expected_labels:
                if actual_tm.confusion_matrix[g][p] != expected_tm.confusion_matrix[g][p]:
                    raise ValueError(
                        f"{role} report target {t_name!r} confusion_matrix[{g!r}][{p!r}] "
                        f"does not match records"
                    )

        if not _opt_float_close(actual_tm.accuracy, expected_tm.accuracy):
            raise ValueError(f"{role} report target {t_name!r} accuracy does not match records")
        if not _opt_float_close(actual_tm.mean_score, expected_tm.mean_score):
            raise ValueError(f"{role} report target {t_name!r} mean_score does not match records")
        if not _opt_float_close(actual_tm.macro_f1, expected_tm.macro_f1):
            raise ValueError(f"{role} report target {t_name!r} macro_f1 does not match records")

        for label, expected_lm in expected_tm.label_metrics.items():
            actual_lm = actual_tm.label_metrics[label]
            if (
                actual_lm.support != expected_lm.support
                or actual_lm.predicted_count != expected_lm.predicted_count
                or actual_lm.tp != expected_lm.tp
                or actual_lm.fp != expected_lm.fp
                or actual_lm.fn != expected_lm.fn
                or not _opt_float_close(actual_lm.precision, expected_lm.precision)
                or not _opt_float_close(actual_lm.recall, expected_lm.recall)
                or not _opt_float_close(actual_lm.f1, expected_lm.f1)
            ):
                raise ValueError(
                    f"{role} report target {t_name!r} label {label!r} metrics do not match records"
                )


def compare_reports(
    baseline_report: EvaluationReport,
    candidate_report: EvaluationReport,
    dataset: EvaluationDataset,
    *,
    baseline_records: Iterable[PredictionRecord] | None = None,
    candidate_records: Iterable[PredictionRecord] | None = None,
    targets: Sequence[ClassificationTarget] | None = None,
) -> EvaluationComparison:
    """Compare a candidate ``EvaluationReport`` against a baseline over a shared dataset."""
    if not isinstance(baseline_report, EvaluationReport):
        raise TypeError("baseline_report must be an EvaluationReport")
    if not isinstance(candidate_report, EvaluationReport):
        raise TypeError("candidate_report must be an EvaluationReport")
    if not isinstance(dataset, EvaluationDataset):
        raise TypeError("dataset must be an EvaluationDataset")
    if not dataset.examples:
        raise ValueError("dataset must be nonempty")
    if not _is_nonblank_str(dataset.split):
        raise ValueError("dataset.split must be a nonblank string")

    if baseline_report.dataset_version != dataset.version or (
        candidate_report.dataset_version != dataset.version
    ):
        raise ValueError(
            f"dataset_version mismatch: dataset={dataset.version!r}, "
            f"baseline={baseline_report.dataset_version!r}, "
            f"candidate={candidate_report.dataset_version!r}"
        )
    if baseline_report.split != dataset.split or candidate_report.split != dataset.split:
        raise ValueError(
            f"split mismatch: dataset={dataset.split!r}, "
            f"baseline={baseline_report.split!r}, candidate={candidate_report.split!r}"
        )

    baseline_target_names = set(baseline_report.targets.keys())
    candidate_target_names = set(candidate_report.targets.keys())
    if not baseline_target_names or baseline_target_names != candidate_target_names:
        raise ValueError(
            f"target mismatch between reports: baseline={sorted(baseline_target_names)}, "
            f"candidate={sorted(candidate_target_names)}"
        )

    synthetic_targets: list[ClassificationTarget] = []
    for t_name, baseline_tm in baseline_report.targets.items():
        candidate_tm = candidate_report.targets[t_name]
        b_labels = tuple(baseline_tm.label_metrics.keys())
        c_labels = tuple(candidate_tm.label_metrics.keys())
        if not b_labels or set(b_labels) != set(c_labels):
            raise ValueError(
                f"label set mismatch for target {t_name!r}: "
                f"baseline={b_labels}, candidate={c_labels}"
            )
        synthetic_targets.append(ClassificationTarget(name=t_name, labels=b_labels))

    explicit_targets: dict[str, ClassificationTarget] | None = None
    if targets is not None:
        explicit_targets = {}
        for t in targets:
            if not isinstance(t, ClassificationTarget):
                raise TypeError("targets must contain ClassificationTarget instances")
            if t.name in explicit_targets:
                raise ValueError(f"duplicate target name: {t.name!r}")
            explicit_targets[t.name] = t
        if set(explicit_targets.keys()) != baseline_target_names:
            raise ValueError("explicit targets do not match report targets")
        for t_name, t in explicit_targets.items():
            if set(t.labels) != set(baseline_report.targets[t_name].label_metrics.keys()):
                raise ValueError(f"explicit target {t_name!r} labels do not match report")

    if set(baseline_report.custom_metrics.keys()) != set(candidate_report.custom_metrics.keys()):
        raise ValueError(
            f"custom_metrics mismatch between reports: "
            f"baseline={sorted(baseline_report.custom_metrics.keys())}, "
            f"candidate={sorted(candidate_report.custom_metrics.keys())}"
        )

    expected_ids: list[str] = []
    expected_examples: dict[str, dspy.Example] = {}
    for example in dataset.examples:
        if not isinstance(example, dspy.Example):
            raise TypeError("dataset.examples must contain dspy.Example instances")
        if "sample_id" not in example or not _is_nonblank_str(example["sample_id"]):
            raise ValueError("every dataset example must have a nonblank string sample_id")
        sample_id = example["sample_id"]
        if sample_id in expected_examples:
            raise ValueError(f"duplicate sample_id in dataset: {sample_id!r}")
        expected_ids.append(sample_id)
        expected_examples[sample_id] = example

    expected_id_tuple = tuple(expected_ids)
    if (
        baseline_report.total_count != len(expected_id_tuple)
        or candidate_report.total_count != len(expected_id_tuple)
    ):
        raise ValueError(
            f"report total_count does not match dataset size ({len(expected_id_tuple)}): "
            f"baseline={baseline_report.total_count}, candidate={candidate_report.total_count}"
        )

    target_tuple = tuple(synthetic_targets)
    baseline_aligned = _validate_and_align_report_records(
        role="baseline",
        report=baseline_report,
        records=baseline_records,
        expected_ids=expected_id_tuple,
        expected_examples=expected_examples,
        synthetic_targets=target_tuple,
        explicit_targets=explicit_targets,
    )
    candidate_aligned = _validate_and_align_report_records(
        role="candidate",
        report=candidate_report,
        records=candidate_records,
        expected_ids=expected_id_tuple,
        expected_examples=expected_examples,
        synthetic_targets=target_tuple,
        explicit_targets=explicit_targets,
    )

    both_correct = 0
    fixed = 0
    regressed = 0
    both_wrong = 0
    for sample_id in expected_id_tuple:
        b_rec = baseline_aligned[sample_id]
        c_rec = candidate_aligned[sample_id]
        if dict(b_rec.gold) != dict(c_rec.gold):
            raise ValueError(
                f"gold label mismatch for sample {sample_id!r}: "
                f"baseline={dict(b_rec.gold)!r}, candidate={dict(c_rec.gold)!r}"
            )
        b_ok = _is_exact_match(b_rec)
        c_ok = _is_exact_match(c_rec)
        if b_ok and c_ok:
            both_correct += 1
        elif not b_ok and c_ok:
            fixed += 1
        elif b_ok and not c_ok:
            regressed += 1
        else:
            both_wrong += 1

    metric_deltas: dict[tuple[str, ...], float | None] = {
        ("valid_output_rate",): _delta(
            candidate_report.valid_output_rate, baseline_report.valid_output_rate
        ),
        ("mean_score",): _delta(candidate_report.mean_score, baseline_report.mean_score),
        ("exact_match_accuracy",): _delta(
            candidate_report.exact_match_accuracy, baseline_report.exact_match_accuracy
        ),
    }

    for t_name, b_tm in baseline_report.targets.items():
        c_tm = candidate_report.targets[t_name]
        metric_deltas[("targets", t_name, "accuracy")] = _delta(c_tm.accuracy, b_tm.accuracy)
        metric_deltas[("targets", t_name, "macro_f1")] = _delta(c_tm.macro_f1, b_tm.macro_f1)
        metric_deltas[("targets", t_name, "mean_score")] = _delta(c_tm.mean_score, b_tm.mean_score)
        for label, b_lm in b_tm.label_metrics.items():
            c_lm = c_tm.label_metrics[label]
            metric_deltas[("targets", t_name, label, "precision")] = _delta(
                c_lm.precision, b_lm.precision
            )
            metric_deltas[("targets", t_name, label, "recall")] = _delta(
                c_lm.recall, b_lm.recall
            )
            metric_deltas[("targets", t_name, label, "f1")] = _delta(c_lm.f1, b_lm.f1)

    for metric_name, b_val in baseline_report.custom_metrics.items():
        c_val = candidate_report.custom_metrics[metric_name]
        metric_deltas[("custom_metrics", metric_name)] = _delta(c_val, b_val)

    return EvaluationComparison(
        baseline=(baseline_report.run_id, baseline_report.candidate_id),
        candidate=(candidate_report.run_id, candidate_report.candidate_id),
        both_correct=both_correct,
        fixed=fixed,
        regressed=regressed,
        both_wrong=both_wrong,
        mean_score_delta=candidate_report.mean_score - baseline_report.mean_score,
        metric_deltas=MappingProxyType(metric_deltas),
    )
