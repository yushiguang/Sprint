"""Pure offline dataset diagnostics, evidence alignment, ranking, and collection gaps."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import exp, isfinite
from typing import Any, ClassVar

import dspy

from . import metrics as _metrics
from ._contracts import ClassificationTarget, EvaluationDataset
from .data import ContrastLibrary
from .metrics import EvaluationAccumulator, EvaluationReport, EvaluationStatistics
from .quality import same_input_conflicts
from .results import PredictionRecord, PredictionStatus, TargetSignal
from .sample_sets import (
    ALLOWED_DIAGNOSTIC_SPLITS,
    MACHINE_TAGS,
    SampleMembership,
    SampleSetResult,
    TagEvidence,
    TrustStatus,
    _example_input_keys,
    _parse_search_ref,
    _require_nonblank,
    _validate_trust,
)


class ReviewReason(StrEnum):
    CONFLICT = "CONFLICT"
    CONSISTENT_DISAGREEMENT = "CONSISTENT_DISAGREEMENT"
    DISAGREEMENT = "DISAGREEMENT"


class CollectionRequestKind(StrEnum):
    SUPPORT_GAP = "SUPPORT_GAP"
    CONFUSION = "CONFUSION"
    BOUNDARY_RECALL = "BOUNDARY_RECALL"
    CONTRAST_GAP = "CONTRAST_GAP"


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value >= 1


def _is_unit_float(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and 0.0 <= float(value) <= 1.0


def compute_margin_from_logprobs(
    logprobs: Mapping[str, float],
    labels: Sequence[str],
) -> float | None:
    """Compute top1 - top2 relative probability margin from complete legal-label logprobs."""
    label_set = set(labels)
    if len(label_set) < 2 or set(logprobs.keys()) != label_set:
        return None
    if not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x) and float(x) <= 0.0
        for x in logprobs.values()
    ):
        return None
    peak = max(float(x) for x in logprobs.values())
    weights = sorted((exp(float(x) - peak) for x in logprobs.values()), reverse=True)
    total = sum(weights)
    if not isfinite(total) or total <= 0.0:
        return None
    return (weights[0] - weights[1]) / total


def compute_margin_from_probabilities(
    probabilities: Mapping[str, float],
    labels: Sequence[str],
    *,
    sum_tolerance: float = 1e-3,
) -> tuple[float, tuple[str, str]] | None:
    """Compute (margin, (top1_label, top2_label)) from a complete legal-label probability mapping."""
    label_set = set(labels)
    if len(label_set) < 2 or set(probabilities.keys()) != label_set:
        return None
    parsed: list[tuple[str, float]] = []
    total = 0.0
    for lbl, val in probabilities.items():
        if not _is_unit_float(val):
            return None
        fval = float(val)
        parsed.append((lbl, fval))
        total += fval
    if abs(total - 1.0) > sum_tolerance:
        return None
    parsed.sort(key=lambda item: (-item[1], item[0]))
    top1_label, top1_prob = parsed[0]
    top2_label, top2_prob = parsed[1]
    margin = max(0.0, top1_prob - top2_prob)
    return margin, (top1_label, top2_label)


@dataclass(frozen=True)
class DiagnosticPolicy:
    version: str
    review_limit: int = 30
    min_sources: int = 2
    min_confusions: int = 3
    min_support: Mapping[tuple[str, str], int] = field(default_factory=dict)
    min_contrasts: Mapping[tuple[str, str, str, str], int] = field(default_factory=dict)
    max_margin: Mapping[tuple[str, str], float] = field(default_factory=dict)
    max_confidence: Mapping[tuple[str, str], float] = field(default_factory=dict)
    collection_hints: Mapping[tuple[str, str, str, str], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonblank(self.version, "version")
        if not _is_positive_int(self.review_limit):
            raise ValueError("review_limit must be a positive integer")
        if type(self.min_sources) is not int or self.min_sources < 2:
            raise ValueError("min_sources must be an integer >= 2")
        if not _is_positive_int(self.min_confusions):
            raise ValueError("min_confusions must be a positive integer")

        for support_key, count in self.min_support.items():
            if not (isinstance(support_key, tuple) and len(support_key) == 2):
                raise ValueError(f"min_support key must be (target, label), got {support_key!r}")
            _require_nonblank(support_key[0], "min_support target")
            _require_nonblank(support_key[1], "min_support label")
            if not _is_positive_int(count):
                raise ValueError(
                    f"min_support threshold for {support_key!r} must be a positive integer"
                )

        seen_contrast_keys: set[tuple[str, str, str, str]] = set()
        for contrast_key, count in self.min_contrasts.items():
            if not (isinstance(contrast_key, tuple) and len(contrast_key) == 4):
                raise ValueError(
                    f"min_contrasts key must be (target, label_a, label_b, tag), got {contrast_key!r}"
                )
            target_name, lbl_a, lbl_b, tag = contrast_key
            _require_nonblank(target_name, "min_contrasts target")
            _require_nonblank(lbl_a, "min_contrasts label_a")
            _require_nonblank(lbl_b, "min_contrasts label_b")
            _require_nonblank(tag, "min_contrasts tag")
            if lbl_a == lbl_b:
                raise ValueError(f"min_contrasts labels must be distinct, got {contrast_key!r}")
            if not _is_positive_int(count):
                raise ValueError(
                    f"min_contrasts threshold for {contrast_key!r} must be a positive integer"
                )
            canonical_key = (target_name, min(lbl_a, lbl_b), max(lbl_a, lbl_b), tag)
            if canonical_key in seen_contrast_keys:
                raise ValueError(f"duplicate unordered min_contrasts key: {contrast_key!r}")
            seen_contrast_keys.add(canonical_key)

        for margin_key, threshold in self.max_margin.items():
            if not (isinstance(margin_key, tuple) and len(margin_key) == 2):
                raise ValueError(
                    f"max_margin key must be (target, profile_id), got {margin_key!r}"
                )
            _require_nonblank(margin_key[0], "max_margin target")
            _require_nonblank(margin_key[1], "max_margin profile_id")
            if not _is_unit_float(threshold):
                raise ValueError(f"max_margin threshold for {margin_key!r} must be in [0, 1]")

        for conf_key, threshold in self.max_confidence.items():
            if not (isinstance(conf_key, tuple) and len(conf_key) == 2):
                raise ValueError(
                    f"max_confidence key must be (target, profile_id), got {conf_key!r}"
                )
            _require_nonblank(conf_key[0], "max_confidence target")
            _require_nonblank(conf_key[1], "max_confidence profile_id")
            if not _is_unit_float(threshold):
                raise ValueError(f"max_confidence threshold for {conf_key!r} must be in [0, 1]")

        for hint_key, hint in self.collection_hints.items():
            if not (isinstance(hint_key, tuple) and len(hint_key) == 4):
                raise ValueError(
                    f"collection_hints key must be (target, label_a, label_b, tag), got {hint_key!r}"
                )
            for part in hint_key:
                _require_nonblank(part, "collection_hints key element")
            _require_nonblank(hint, "collection_hints value")


@dataclass(frozen=True)
class EvidenceSource:
    report: EvaluationReport
    family_id: str
    records: Sequence[PredictionRecord] | None = None
    seen_sample_ids: frozenset[str] = field(default_factory=frozenset)
    source_ref: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.report, EvaluationReport):
            raise TypeError(
                f"report must be an EvaluationReport, got {type(self.report).__name__}"
            )
        _require_nonblank(self.family_id, "family_id")
        if self.source_ref is not None:
            _require_nonblank(self.source_ref, "source_ref")


@dataclass(frozen=True)
class SearchEvidence:
    """Persisted candidate predictions from search on the validation split."""

    run_id: str
    candidate_id: str
    dataset_version: str
    records: tuple[PredictionRecord, ...]
    source_ref: str

    # Search candidates lack independent family provenance, even across runs.
    family_id: ClassVar[str] = "search"
    seen_sample_ids: ClassVar[frozenset[str]] = frozenset()

    def __post_init__(self) -> None:
        if _parse_search_ref(self.source_ref) != (self.run_id, self.candidate_id):
            raise ValueError("search source_ref does not match run_id and candidate_id")
        _require_nonblank(self.dataset_version, "dataset_version")


@dataclass(frozen=True)
class SourceVote:
    source_ref: str
    family_id: str
    predicted: str | None
    status: PredictionStatus
    seen_in_training: bool = False


@dataclass(frozen=True)
class ReviewItem:
    sample_id: str
    target: str
    gold: str
    priority: int
    reasons: tuple[str, ...]
    source_votes: tuple[SourceVote, ...]
    supporting_family_count: int
    alternative_label: str | None
    conflict_group_id: str | None = None
    conflict_sample_ids: tuple[str, ...] = ()
    suggested_check: str = ""


@dataclass(frozen=True)
class OutputIssue:
    source_ref: str
    family_id: str
    status: PredictionStatus
    sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class CollectionRequest:
    kind: CollectionRequestKind
    target: str
    reason: str
    evidence: Mapping[str, Any]
    metric_scope: str
    suggested_count: int | None
    unit: str | None
    sample_ids: tuple[str, ...] = ()
    group_ids: tuple[str, ...] = ()
    action: str = ""


@dataclass(frozen=True)
class DiagnosticReport:
    dataset_version: str
    split: str
    policy_version: str
    source_refs: tuple[str, ...]
    reference: tuple[str, str] | None
    contrast_library_version: str | None
    review_items: tuple[ReviewItem, ...]
    review_counts_by_priority: Mapping[int, int]
    output_issues: tuple[OutputIssue, ...]
    collection_requests: tuple[CollectionRequest, ...]
    sample_sets: SampleSetResult
    unavailable_checks: tuple[str, ...]
    signal_coverage: Mapping[tuple[str, str], tuple[int, int]]
    signal_unavailable_reasons: Mapping[tuple[str, str], Mapping[str, int]]


@dataclass(frozen=True)
class _AlignedSource:
    source: EvidenceSource | SearchEvidence
    source_ref: str
    report_key: tuple[str, str]
    records_by_id: Mapping[str, PredictionRecord]


def _resolve_source_ref(source: EvidenceSource) -> str:
    if source.source_ref is not None:
        return source.source_ref
    return f"{source.report.run_id}:{source.report.candidate_id}"


def _extract_metadata(example: dspy.Example) -> Mapping[str, Any]:
    raw = example.get("metadata")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"example {example.get('sample_id')!r} metadata must be a mapping")
    return raw


def _validate_policy_against_targets(
    policy: DiagnosticPolicy,
    target_map: Mapping[str, ClassificationTarget],
) -> None:
    for target_name, label in policy.min_support:
        if target_name not in target_map:
            raise ValueError(f"min_support references unknown target {target_name!r}")
        if label not in target_map[target_name].labels:
            raise ValueError(
                f"min_support references unknown label {label!r} for target {target_name!r}"
            )
    for target_name, lbl_a, lbl_b, _tag in policy.min_contrasts:
        if target_name not in target_map:
            raise ValueError(f"min_contrasts references unknown target {target_name!r}")
        labels = target_map[target_name].labels
        if lbl_a not in labels or lbl_b not in labels:
            raise ValueError(
                f"min_contrasts references unknown label ({lbl_a!r}, {lbl_b!r}) for target {target_name!r}"
            )
    for target_name, _profile in policy.max_margin:
        if target_name not in target_map:
            raise ValueError(f"max_margin references unknown target {target_name!r}")
    for target_name, _profile in policy.max_confidence:
        if target_name not in target_map:
            raise ValueError(f"max_confidence references unknown target {target_name!r}")


def _opt_float_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _verify_report_summary(
    report: EvaluationReport,
    recomputed: EvaluationStatistics,
    report_key: tuple[str, str],
) -> None:
    if (
        report.total_count != recomputed.total_count
        or report.valid_count != recomputed.valid_count
        or report.invalid_count != recomputed.invalid_count
    ):
        raise ValueError(
            f"report {report_key!r} counts ({report.total_count}, {report.valid_count}, "
            f"{report.invalid_count}) do not match records ({recomputed.total_count}, "
            f"{recomputed.valid_count}, {recomputed.invalid_count})"
        )
    if not _opt_float_close(report.valid_output_rate, recomputed.valid_output_rate):
        raise ValueError(f"report {report_key!r} valid_output_rate does not match records")
    if not _opt_float_close(report.mean_score, recomputed.mean_score):
        raise ValueError(f"report {report_key!r} mean_score does not match records")
    if not _opt_float_close(report.exact_match_accuracy, recomputed.exact_match_accuracy):
        raise ValueError(f"report {report_key!r} exact_match_accuracy does not match records")

    for t_name, expected_tm in recomputed.targets.items():
        actual_tm = report.targets[t_name]
        expected_labels = set(expected_tm.label_metrics.keys())
        if set(actual_tm.invalid_by_gold.keys()) != expected_labels:
            raise ValueError(
                f"report {report_key!r} target {t_name!r} invalid_by_gold keys mismatch"
            )
        if set(actual_tm.confusion_matrix.keys()) != expected_labels:
            raise ValueError(
                f"report {report_key!r} target {t_name!r} confusion_matrix rows mismatch"
            )
        for gold_lbl in expected_labels:
            if actual_tm.invalid_by_gold[gold_lbl] != expected_tm.invalid_by_gold[gold_lbl]:
                raise ValueError(
                    f"report {report_key!r} target {t_name!r} invalid_by_gold[{gold_lbl!r}] "
                    f"does not match records"
                )
            if set(actual_tm.confusion_matrix[gold_lbl].keys()) != expected_labels:
                raise ValueError(
                    f"report {report_key!r} target {t_name!r} confusion_matrix[{gold_lbl!r}] "
                    f"keys mismatch"
                )
            for pred_lbl in expected_labels:
                if (
                    actual_tm.confusion_matrix[gold_lbl][pred_lbl]
                    != expected_tm.confusion_matrix[gold_lbl][pred_lbl]
                ):
                    raise ValueError(
                        f"report {report_key!r} target {t_name!r} "
                        f"confusion_matrix[{gold_lbl!r}][{pred_lbl!r}] does not match records"
                    )
        if not _opt_float_close(actual_tm.accuracy, expected_tm.accuracy):
            raise ValueError(
                f"report {report_key!r} target {t_name!r} accuracy does not match records"
            )
        if not _opt_float_close(actual_tm.mean_score, expected_tm.mean_score):
            raise ValueError(
                f"report {report_key!r} target {t_name!r} mean_score does not match records"
            )
        if not _opt_float_close(actual_tm.macro_f1, expected_tm.macro_f1):
            raise ValueError(
                f"report {report_key!r} target {t_name!r} macro_f1 does not match records"
            )
        for lbl, expected_lm in expected_tm.label_metrics.items():
            actual_lm = actual_tm.label_metrics[lbl]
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
                    f"report {report_key!r} target {t_name!r} label {lbl!r} metrics "
                    f"do not match records"
                )


def _prepare_report(
    source: EvidenceSource,
    dataset: EvaluationDataset,
    targets: Sequence[ClassificationTarget],
    report_key: tuple[str, str],
) -> tuple[tuple[PredictionRecord, ...], EvaluationAccumulator]:
    report = source.report
    expected_count = len(dataset.examples)
    if report.split != dataset.split:
        raise ValueError(
            f"report {report_key!r} split {report.split!r} "
            f"does not match dataset split {dataset.split!r}"
        )
    if report.total_count != expected_count:
        raise ValueError(
            f"report {report_key!r} total_count {report.total_count!r} "
            f"does not match dataset size {expected_count}"
        )

    report_targets = report.targets
    if not isinstance(report_targets, Mapping):
        raise TypeError(f"report {report_key!r} missing targets mapping")
    for target in targets:
        if target.name not in report_targets:
            raise ValueError(f"report {report_key!r} missing required target {target.name!r}")
        report_labels = set(report_targets[target.name].label_metrics.keys())
        if report_labels != set(target.labels):
            raise ValueError(
                f"report {report_key!r} target {target.name!r} labels {sorted(report_labels)} "
                f"do not match expected {sorted(target.labels)}"
            )

    report_records = report.records
    if source.records is not None:
        records = tuple(source.records)
        if report_records is not None and tuple(report_records) != records:
            raise ValueError(
                f"conflicting records between report and source for {report_key!r}"
            )
    elif report_records is not None:
        records = tuple(report_records)
    else:
        raise ValueError(
            f"external report {report_key!r} has records=None; confirmed records must be passed"
        )

    if len(records) != expected_count:
        raise ValueError(
            f"report {report_key!r} has {len(records)} records, expected {expected_count}"
        )

    expected_digest = report.records_digest
    if report_records is None and not expected_digest:
        raise ValueError(f"external report {report_key!r} requires records_digest")
    if expected_digest is not None:
        actual_digest = _metrics.records_digest(records)
        if actual_digest != expected_digest:
            raise ValueError(
                f"report {report_key!r} records_digest mismatch: "
                f"expected {expected_digest!r}, got {actual_digest!r}"
            )

    synthetic_targets = tuple(
        ClassificationTarget(name=t_name, labels=tuple(tm.label_metrics.keys()))
        for t_name, tm in report_targets.items()
    )
    return records, EvaluationAccumulator(synthetic_targets)


def _align_sources(
    dataset: EvaluationDataset,
    examples_by_id: Mapping[str, dspy.Example],
    targets: Sequence[ClassificationTarget],
    sources: Sequence[EvidenceSource | SearchEvidence],
) -> tuple[_AlignedSource, ...]:
    aligned: list[_AlignedSource] = []
    seen_report_keys: set[tuple[str, str]] = set()
    expected_count = len(examples_by_id)

    if dataset.split == "validation" and not sources:
        raise ValueError("validation split requires persisted search evidence")
    for source in sources:
        evidence: SearchEvidence | EvaluationReport
        if isinstance(source, SearchEvidence):
            if dataset.split != "validation":
                raise ValueError("search evidence requires the validation split")
            evidence = source
        else:
            if dataset.split == "validation":
                raise ValueError("validation split requires persisted search evidence")
            evidence = source.report
        run_id = _require_nonblank(evidence.run_id, "report.run_id")
        candidate_id = _require_nonblank(evidence.candidate_id, "report.candidate_id")
        report_key = (run_id, candidate_id)
        if report_key in seen_report_keys:
            raise ValueError(f"duplicate evidence report: {report_key!r}")
        seen_report_keys.add(report_key)

        if evidence.dataset_version != dataset.version:
            raise ValueError(
                f"source {report_key!r} dataset_version {evidence.dataset_version!r} "
                f"does not match dataset version {dataset.version!r}"
            )
        if isinstance(source, SearchEvidence):
            records = source.records
            if len(records) != expected_count:
                raise ValueError(
                    f"search {report_key!r} has {len(records)} records, expected {expected_count}"
                )
            accumulator = EvaluationAccumulator(targets)
            source_ref = source.source_ref
        else:
            records, accumulator = _prepare_report(source, dataset, targets, report_key)
            source_ref = _resolve_source_ref(source)

        records_by_id: dict[str, PredictionRecord] = {}
        for rec in records:
            if not isinstance(rec, PredictionRecord):
                raise TypeError("expected PredictionRecord")
            if rec.candidate_id != candidate_id:
                raise ValueError(
                    f"record for sample {rec.sample_id!r} has candidate_id {rec.candidate_id!r}, "
                    f"expected {candidate_id!r}"
                )
            if rec.sample_id not in examples_by_id:
                raise ValueError(
                    f"record references unknown sample_id {rec.sample_id!r} in source {report_key!r}"
                )
            if rec.sample_id in records_by_id:
                raise ValueError(
                    f"duplicate prediction record for sample_id {rec.sample_id!r} in source {report_key!r}"
                )

            example = examples_by_id[rec.sample_id]
            if isinstance(source, SearchEvidence) and rec.entity_ids != example.get("entity_ids", {}):
                raise ValueError(f"entity_ids mismatch for sample {rec.sample_id!r}")
            for target in targets:
                expected_gold = example[target.gold_field]
                if rec.gold.get(target.name) != expected_gold:
                    raise ValueError(
                        f"gold mismatch for sample {rec.sample_id!r} target {target.name!r}: "
                        f"record has {rec.gold.get(target.name)!r}, dataset has {expected_gold!r}"
                    )
                if target.name not in rec.predicted:
                    raise ValueError(
                        f"record for sample {rec.sample_id!r} missing predicted entry for {target.name!r}"
                    )
                if rec.status == PredictionStatus.VALID:
                    pred_label = rec.predicted[target.name]
                    if pred_label not in target.labels:
                        raise ValueError(
                            f"VALID record for sample {rec.sample_id!r} has illegal label "
                            f"{pred_label!r} for target {target.name!r}"
                        )

            accumulator.add(rec)
            records_by_id[rec.sample_id] = rec

        if isinstance(source, EvidenceSource):
            _verify_report_summary(source.report, accumulator.finalize(), report_key)

        aligned.append(
            _AlignedSource(
                source=source,
                source_ref=source_ref,
                report_key=report_key,
                records_by_id=records_by_id,
            )
        )

    aligned.sort(key=lambda item: (item.source.family_id, item.source_ref, item.report_key))
    return tuple(aligned)


def _select_reference(
    aligned_sources: Sequence[_AlignedSource],
    reference: tuple[str, str] | None,
) -> _AlignedSource | None:
    if not aligned_sources:
        if reference is not None:
            raise ValueError("reference cannot be specified when no evidence sources are provided")
        return None
    if len(aligned_sources) == 1:
        only = aligned_sources[0]
        if reference is not None and reference != only.report_key:
            raise ValueError(
                f"reference {reference!r} does not match single source {only.report_key!r}"
            )
        return only
    if reference is None:
        raise ValueError(
            "reference=(run_id, candidate_id) is required when multiple evidence sources are provided"
        )
    for item in aligned_sources:
        if item.report_key == reference:
            return item
    raise ValueError(f"reference {reference!r} not found among provided evidence sources")


def diagnose_dataset(
    dataset: EvaluationDataset,
    targets: Sequence[ClassificationTarget],
    policy: DiagnosticPolicy,
    sources: Sequence[EvidenceSource | SearchEvidence] = (),
    contrast_library: ContrastLibrary | None = None,
    reference: tuple[str, str] | None = None,
) -> DiagnosticReport:
    """Diagnose a versioned split; validation requires persisted search evidence."""
    if contrast_library is not None and not isinstance(contrast_library, ContrastLibrary):
        raise TypeError(
            f"contrast_library must be a ContrastLibrary or None, got {type(contrast_library).__name__}"
        )
    if dataset.split not in ALLOWED_DIAGNOSTIC_SPLITS:
        raise ValueError(
            f"diagnose_dataset only accepts {sorted(ALLOWED_DIAGNOSTIC_SPLITS)} splits, "
            f"got {dataset.split!r}"
        )
    dataset_version = _require_nonblank(dataset.version, "dataset.version")
    if not dataset.examples:
        raise ValueError("dataset.examples must be non-empty")
    if not targets:
        raise ValueError("targets must be non-empty")

    target_map: dict[str, ClassificationTarget] = {}
    for target in targets:
        if target.name in target_map:
            raise ValueError(f"duplicate target name: {target.name!r}")
        target_map[target.name] = target
    ordered_targets = tuple(sorted(targets, key=lambda t: t.name))
    _validate_policy_against_targets(policy, target_map)

    examples_by_id: dict[str, dspy.Example] = {}
    metadata_by_id: dict[str, Mapping[str, Any]] = {}
    for ex in dataset.examples:
        sid = _require_nonblank(ex.get("sample_id"), "example.sample_id")
        if sid in examples_by_id:
            raise ValueError(f"duplicate sample_id {sid!r} in dataset")
        input_keys = set(_example_input_keys(ex))
        for target in ordered_targets:
            if target.gold_field in input_keys:
                raise ValueError(
                    f"gold field {target.gold_field!r} must not be in example inputs for {sid!r}"
                )
            gold = ex.get(target.gold_field)
            if gold not in target.labels:
                raise ValueError(
                    f"sample {sid!r} has invalid gold label {gold!r} for target {target.name!r}"
                )
        examples_by_id[sid] = ex
        metadata_by_id[sid] = _extract_metadata(ex)

    aligned_sources = _align_sources(dataset, examples_by_id, ordered_targets, sources)
    ref_source = _select_reference(aligned_sources, reference)
    effective_reference = ref_source.report_key if ref_source is not None else None
    source_refs = tuple(item.source_ref for item in aligned_sources)

    unavailable_checks: list[str] = []
    coverage: dict[tuple[str, str], tuple[int, int]] = {}
    signal_coverage: dict[tuple[str, str], tuple[int, int]] = {}
    signal_unavailable_reasons: dict[tuple[str, str], dict[str, int]] = {}

    # Track per-(sample_id, target) tags, evidence, and group IDs for SampleSetResult.
    sample_tags: dict[tuple[str, str], set[str]] = defaultdict(set)
    sample_reasons: dict[tuple[str, str], list[TagEvidence]] = defaultdict(list)
    sample_group_ids: dict[tuple[str, str], set[str]] = defaultdict(set)

    # Record contrast group memberships for samples in dataset.
    if contrast_library is not None:
        for group in contrast_library.groups:
            if group.target not in target_map:
                continue
            for ex in group.examples:
                sid = ex.get("sample_id")
                if isinstance(sid, str) and sid in examples_by_id:
                    sample_group_ids[(sid, group.target)].add(group.group_id)

    # 1. Same-input conflicting labels check.
    conflicts, missing_input_count = same_input_conflicts(examples_by_id, ordered_targets)

    checked_input_count = len(examples_by_id) - missing_input_count
    if missing_input_count > 0:
        unavailable_checks.append(
            f"same_input_conflict: missing inputs or verified input_fingerprint for "
            f"{missing_input_count} sample(s)"
        )

    conflict_info: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
    for target in ordered_targets:
        coverage[(target.name, "same_input_conflict")] = (checked_input_count, missing_input_count)
    for conflict in conflicts:
        for sid in conflict.sample_ids:
            key = (sid, conflict.target)
            conflict_info[key] = (conflict.group_id, conflict.sample_ids)
            sample_tags[key].add("SUSPECTED_LABEL")
            sample_group_ids[key].add(conflict.group_id)
            sample_reasons[key].append(
                TagEvidence(
                    tag="SUSPECTED_LABEL",
                    reason_code=ReviewReason.CONFLICT.value,
                    rule_version=conflict.rule_version,
                    related_sample_ids=conflict.sample_ids,
                    related_group_ids=(conflict.group_id,),
                    details={"distinct_gold_labels": conflict.distinct_gold_labels},
                )
            )

    # 2. Output issues and multi-source disagreement checks.
    output_issues: list[OutputIssue] = []
    if not aligned_sources:
        unavailable_checks.append("source_disagreement: no evidence sources provided")
        for target in ordered_targets:
            coverage[(target.name, "source_disagreement")] = (0, len(examples_by_id))
    else:
        for aligned in aligned_sources:
            invalid_by_status: dict[PredictionStatus, list[str]] = defaultdict(list)
            for sid, rec in aligned.records_by_id.items():
                if rec.status != PredictionStatus.VALID:
                    invalid_by_status[rec.status].append(sid)
            for status, sids in sorted(invalid_by_status.items(), key=lambda kv: kv[0].value):
                output_issues.append(
                    OutputIssue(
                        source_ref=aligned.source_ref,
                        family_id=aligned.source.family_id,
                        status=status,
                        sample_ids=tuple(sorted(sids)),
                    )
                )
        output_issues.sort(key=lambda item: (item.source_ref, item.status.value))

        for target in ordered_targets:
            checked = 0
            for sid in examples_by_id:
                if any(
                    aligned.records_by_id[sid].status == PredictionStatus.VALID
                    for aligned in aligned_sources
                ):
                    checked += 1
            coverage[(target.name, "source_disagreement")] = (
                checked,
                len(examples_by_id) - checked,
            )

    # Build review items (per sample_id, target).
    all_review_items: list[ReviewItem] = []
    for target in ordered_targets:
        for sid in sorted(examples_by_id):
            gold = examples_by_id[sid][target.gold_field]
            reasons: list[str] = []
            votes: list[SourceVote] = []
            family_valid_labels: dict[str, set[str]] = defaultdict(set)

            for aligned in aligned_sources:
                rec = aligned.records_by_id[sid]
                pred = rec.predicted[target.name] if rec.status == PredictionStatus.VALID else None
                votes.append(
                    SourceVote(
                        source_ref=aligned.source_ref,
                        family_id=aligned.source.family_id,
                        predicted=pred,
                        status=rec.status,
                        seen_in_training=sid in aligned.source.seen_sample_ids,
                    )
                )
                if rec.status == PredictionStatus.VALID and pred is not None:
                    family_valid_labels[aligned.source.family_id].add(pred)

            has_conflict = (sid, target.name) in conflict_info
            if has_conflict:
                reasons.append(ReviewReason.CONFLICT.value)

            all_valid_votes = {lbl for lbls in family_valid_labels.values() for lbl in lbls}
            non_gold_votes = all_valid_votes - {gold}

            # Count non-conflicting families supporting each alternative label.
            alt_family_counts: Counter[str] = Counter()
            for fam_labels in family_valid_labels.values():
                if len(fam_labels) == 1:
                    only_label = next(iter(fam_labels))
                    if only_label != gold:
                        alt_family_counts[only_label] += 1

            supporting_family_count = 0
            alternative_label: str | None = None
            if alt_family_counts:
                alternative_label, supporting_family_count = min(
                    alt_family_counts.items(),
                    key=lambda kv: (-kv[1], kv[0]),
                )

            disagreement_reason: ReviewReason | None = None
            if non_gold_votes:
                if (
                    len(family_valid_labels) >= policy.min_sources
                    and len(all_valid_votes) == 1
                ):
                    disagreement_reason = ReviewReason.CONSISTENT_DISAGREEMENT
                else:
                    disagreement_reason = ReviewReason.DISAGREEMENT
                reasons.append(disagreement_reason.value)

            if not reasons:
                continue

            if has_conflict:
                priority = 1
                conflict_gid, conflict_sids = conflict_info[(sid, target.name)]
                suggested_check = (
                    "Verify whether labels conflict due to annotation error, rule ambiguity, "
                    "or uncaptured external context across the conflict group."
                )
            elif disagreement_reason == ReviewReason.CONSISTENT_DISAGREEMENT:
                priority = 2
                conflict_gid, conflict_sids = None, ()
                suggested_check = (
                    f"Re-annotate according to rules; {supporting_family_count} independent "
                    f"source families agree on {alternative_label!r} instead of {gold!r}."
                )
            else:
                priority = 3
                conflict_gid, conflict_sids = None, ()
                suggested_check = (
                    "Low-priority spot check; disagreement may reflect model error or family conflict."
                )

            # Tagging rules before truncation:
            # Priority 1 & 2 -> SUSPECTED_LABEL; Priority 3 -> DISAGREEMENT.
            if disagreement_reason == ReviewReason.CONSISTENT_DISAGREEMENT:
                sample_tags[(sid, target.name)].add("SUSPECTED_LABEL")
                sample_reasons[(sid, target.name)].append(
                    TagEvidence(
                        tag="SUSPECTED_LABEL",
                        reason_code=ReviewReason.CONSISTENT_DISAGREEMENT.value,
                        observed=float(supporting_family_count),
                        threshold=float(policy.min_sources),
                        details={
                            "gold": gold,
                            "alternative_label": alternative_label,
                            "families": tuple(sorted(family_valid_labels.keys())),
                        },
                    )
                )
            elif disagreement_reason == ReviewReason.DISAGREEMENT and priority == 3:
                sample_tags[(sid, target.name)].add("DISAGREEMENT")
                sample_reasons[(sid, target.name)].append(
                    TagEvidence(
                        tag="DISAGREEMENT",
                        reason_code=ReviewReason.DISAGREEMENT.value,
                        observed=float(supporting_family_count),
                        threshold=float(policy.min_sources),
                        details={
                            "gold": gold,
                            "alternative_label": alternative_label,
                            "observed_labels": tuple(sorted(all_valid_votes)),
                        },
                    )
                )

            all_review_items.append(
                ReviewItem(
                    sample_id=sid,
                    target=target.name,
                    gold=gold,
                    priority=priority,
                    reasons=tuple(reasons),
                    source_votes=tuple(votes),
                    supporting_family_count=supporting_family_count,
                    alternative_label=alternative_label,
                    conflict_group_id=conflict_gid,
                    conflict_sample_ids=conflict_sids,
                    suggested_check=suggested_check,
                )
            )

    all_review_items.sort(
        key=lambda item: (
            item.priority,
            -item.supporting_family_count,
            item.target,
            item.sample_id,
        )
    )
    review_counts_by_priority = {
        1: sum(1 for item in all_review_items if item.priority == 1),
        2: sum(1 for item in all_review_items if item.priority == 2),
        3: sum(1 for item in all_review_items if item.priority == 3),
    }
    truncated_review_items = tuple(all_review_items[: policy.review_limit])

    # 3. Boundary signals (low margin & low confidence) on reference report.
    low_margin_hits: dict[tuple[str, tuple[str, str]], list[tuple[float, str]]] = defaultdict(list)
    low_margin_sample_set: dict[str, set[str]] = defaultdict(set)
    low_confidence_hits: dict[str, list[tuple[float, str]]] = defaultdict(list)

    if ref_source is None:
        if policy.max_margin:
            unavailable_checks.append("low_margin: no reference report provided")
            for target in ordered_targets:
                if any(tgt == target.name for tgt, _ in policy.max_margin):
                    pair = (0, len(examples_by_id))
                    signal_coverage[(target.name, "low_margin")] = pair
                    coverage[(target.name, "low_margin")] = pair
                    signal_unavailable_reasons[(target.name, "low_margin")] = {
                        "no_reference_report": len(examples_by_id)
                    }
        if policy.max_confidence:
            unavailable_checks.append("low_confidence: no reference report provided")
            for target in ordered_targets:
                if any(tgt == target.name for tgt, _ in policy.max_confidence):
                    pair = (0, len(examples_by_id))
                    signal_coverage[(target.name, "low_confidence")] = pair
                    coverage[(target.name, "low_confidence")] = pair
                    signal_unavailable_reasons[(target.name, "low_confidence")] = {
                        "no_reference_report": len(examples_by_id)
                    }
    else:
        for target in ordered_targets:
            margin_profiles = {
                pid for (tgt, pid) in policy.max_margin if tgt == target.name
            }
            conf_profiles = {
                pid for (tgt, pid) in policy.max_confidence if tgt == target.name
            }

            if margin_profiles:
                valid_margin = 0
                unavail_margin: Counter[str] = Counter()
                for sid in sorted(examples_by_id):
                    rec = ref_source.records_by_id[sid]
                    if rec.status != PredictionStatus.VALID:
                        unavail_margin["invalid_prediction"] += 1
                        continue
                    sig: TargetSignal | None = (
                        rec.signals.get(target.name) if rec.signals is not None else None
                    )
                    if sig is None:
                        unavail_margin["missing_signal"] += 1
                        continue
                    if (target.name, sig.profile_id) not in policy.max_margin:
                        unavail_margin["profile_mismatch"] += 1
                        continue
                    if sig.probabilities is None:
                        unavail_margin[sig.unavailable_reason or "missing_probabilities"] += 1
                        continue
                    computed = compute_margin_from_probabilities(sig.probabilities, target.labels)
                    if computed is None:
                        unavail_margin["invalid_probabilities"] += 1
                        continue
                    gap, top2 = computed
                    valid_margin += 1
                    threshold = float(policy.max_margin[(target.name, sig.profile_id)])
                    if 0.0 <= gap <= threshold:
                        unordered_pair = (min(top2[0], top2[1]), max(top2[0], top2[1]))
                        low_margin_hits[(target.name, unordered_pair)].append((gap, sid))
                        low_margin_sample_set[target.name].add(sid)
                        for tag_name in ("LOW_MARGIN", "BOUNDARY"):
                            sample_tags[(sid, target.name)].add(tag_name)
                            sample_reasons[(sid, target.name)].append(
                                TagEvidence(
                                    tag=tag_name,
                                    reason_code="LOW_MARGIN",
                                    source_ref=ref_source.source_ref,
                                    observed=gap,
                                    threshold=threshold,
                                    details={
                                        "top2": top2,
                                        "label_pair": unordered_pair,
                                        "profile_id": sig.profile_id,
                                    },
                                )
                            )

                unavail_total = sum(unavail_margin.values())
                signal_coverage[(target.name, "low_margin")] = (valid_margin, unavail_total)
                coverage[(target.name, "low_margin")] = (valid_margin, unavail_total)
                if unavail_margin:
                    signal_unavailable_reasons[(target.name, "low_margin")] = dict(
                        sorted(unavail_margin.items())
                    )
                    if valid_margin == 0:
                        unavailable_checks.append(
                            f"low_margin[{target.name}]: unavailable for all {unavail_total} sample(s)"
                        )

            if conf_profiles:
                valid_conf = 0
                unavail_conf: Counter[str] = Counter()
                for sid in sorted(examples_by_id):
                    rec = ref_source.records_by_id[sid]
                    if rec.status != PredictionStatus.VALID:
                        unavail_conf["invalid_prediction"] += 1
                        continue
                    sig = rec.signals.get(target.name) if rec.signals is not None else None
                    if sig is None:
                        unavail_conf["missing_signal"] += 1
                        continue
                    if (target.name, sig.profile_id) not in policy.max_confidence:
                        unavail_conf["profile_mismatch"] += 1
                        continue
                    if sig.confidence is None:
                        unavail_conf[sig.unavailable_reason or "missing_confidence"] += 1
                        continue
                    if not _is_unit_float(sig.confidence):
                        unavail_conf["invalid_confidence"] += 1
                        continue
                    conf_val = float(sig.confidence)
                    valid_conf += 1
                    threshold = float(policy.max_confidence[(target.name, sig.profile_id)])
                    if 0.0 <= conf_val <= threshold:
                        low_confidence_hits[target.name].append((conf_val, sid))
                        sample_tags[(sid, target.name)].add("LOW_CONFIDENCE")
                        sample_reasons[(sid, target.name)].append(
                            TagEvidence(
                                tag="LOW_CONFIDENCE",
                                reason_code="LOW_CONFIDENCE",
                                source_ref=ref_source.source_ref,
                                observed=conf_val,
                                threshold=threshold,
                                details={"profile_id": sig.profile_id},
                            )
                        )

                unavail_total = sum(unavail_conf.values())
                signal_coverage[(target.name, "low_confidence")] = (valid_conf, unavail_total)
                coverage[(target.name, "low_confidence")] = (valid_conf, unavail_total)
                if unavail_conf:
                    signal_unavailable_reasons[(target.name, "low_confidence")] = dict(
                        sorted(unavail_conf.items())
                    )
                    if valid_conf == 0:
                        unavailable_checks.append(
                            f"low_confidence[{target.name}]: unavailable for all {unavail_total} sample(s)"
                        )

    # 4. Collection requests (清单二).
    collection_requests: list[CollectionRequest] = []

    # 4a. Support gaps.
    for (target_name, label), required in sorted(policy.min_support.items()):
        target = target_map[target_name]
        matching_sids = [
            sid
            for sid in sorted(examples_by_id)
            if examples_by_id[sid][target.gold_field] == label
        ]
        current = len(matching_sids)
        dup_entity_rows: dict[str, int] = {}
        if dataset.group_by:
            for gkey in dataset.group_by:
                seen_vals: set[str] = set()
                dups = 0
                for sid in matching_sids:
                    eids = examples_by_id[sid].get("entity_ids")
                    if isinstance(eids, Mapping) and isinstance(eids.get(gkey), str):
                        val = eids[gkey]
                        if val in seen_vals:
                            dups += 1
                        else:
                            seen_vals.add(val)
                if dups > 0:
                    dup_entity_rows[gkey] = dups

        if current < required:
            deficit = required - current
            collection_requests.append(
                CollectionRequest(
                    kind=CollectionRequestKind.SUPPORT_GAP,
                    target=target_name,
                    reason=(
                        f"gold support for label {label!r} is {current}, below min_support {required}"
                    ),
                    evidence={
                        "label": label,
                        "current_support": current,
                        "min_support": required,
                        "duplicate_entity_rows": dup_entity_rows,
                    },
                    metric_scope=f"dataset:{dataset_version}:{dataset.split}",
                    suggested_count=deficit,
                    unit="samples",
                    sample_ids=tuple(matching_sids),
                    action=(
                        f"Collect at least {deficit} additional verified sample(s) with label "
                        f"{label!r} for target {target_name!r} in split {dataset.split!r}."
                    ),
                )
            )

    # 4b. Directed confusions (reference report only).
    if ref_source is None:
        unavailable_checks.append("confusion_analysis: no reference report provided")
    else:
        for target in ordered_targets:
            gold_support: Counter[str] = Counter()
            confusions: dict[tuple[str, str], list[str]] = defaultdict(list)
            for sid in sorted(examples_by_id):
                gold = examples_by_id[sid][target.gold_field]
                gold_support[gold] += 1
                rec = ref_source.records_by_id[sid]
                if rec.status != PredictionStatus.VALID:
                    continue
                pred = rec.predicted[target.name]
                if pred is not None and pred != gold:
                    confusions[(gold, pred)].append(sid)

            for (gold, pred), confused_sids in sorted(confusions.items()):
                count = len(confused_sids)
                if count < policy.min_confusions:
                    continue
                reverse_count = len(confusions.get((pred, gold), ()))
                collection_requests.append(
                    CollectionRequest(
                        kind=CollectionRequestKind.CONFUSION,
                        target=target.name,
                        reason=(
                            f"directed confusion {gold!r} -> {pred!r} occurred {count} times "
                            f"(min_confusions={policy.min_confusions})"
                        ),
                        evidence={
                            "gold": gold,
                            "predicted": pred,
                            "count": count,
                            "gold_support": gold_support[gold],
                            "reverse_count": reverse_count,
                            "reference": ref_source.report_key,
                        },
                        metric_scope=f"reference:{ref_source.source_ref}",
                        suggested_count=None,
                        unit=None,
                        sample_ids=tuple(sorted(confused_sids)),
                        action=(
                            f"Check rules and suspected labels for {gold!r} -> {pred!r} on target "
                            f"{target.name!r}, then collect minimal boundary contrasts separating "
                            f"{gold!r} and {pred!r}."
                        ),
                    )
                )

    # 4c. Boundary recall (low margin by unordered top-2 pair; low-confidence-only separately).
    if ref_source is not None:
        for (target_name, label_pair), hits in sorted(low_margin_hits.items()):
            ordered_hits = sorted(hits, key=lambda item: (item[0], item[1]))
            collection_requests.append(
                CollectionRequest(
                    kind=CollectionRequestKind.BOUNDARY_RECALL,
                    target=target_name,
                    reason=(
                        f"{len(ordered_hits)} low-margin sample(s) near boundary "
                        f"({label_pair[0]!r}, {label_pair[1]!r})"
                    ),
                    evidence={
                        "signal": "low_margin",
                        "label_pair": label_pair,
                        "hit_count": len(ordered_hits),
                        "min_margin": ordered_hits[0][0],
                    },
                    metric_scope=f"reference:{ref_source.source_ref}",
                    suggested_count=None,
                    unit=None,
                    sample_ids=tuple(sid for _, sid in ordered_hits),
                    action=(
                        f"Inspect lowest-margin samples for ({label_pair[0]!r}, {label_pair[1]!r}) "
                        f"and create minimal contrast pairs changing only the deciding cue."
                    ),
                )
            )

        for target in ordered_targets:
            lc_only = [
                (conf, sid)
                for conf, sid in low_confidence_hits.get(target.name, ())
                if sid not in low_margin_sample_set.get(target.name, set())
            ]
            if not lc_only:
                continue
            lc_only.sort(key=lambda item: (item[0], item[1]))
            collection_requests.append(
                CollectionRequest(
                    kind=CollectionRequestKind.BOUNDARY_RECALL,
                    target=target.name,
                    reason=(
                        f"{len(lc_only)} low-confidence-only sample(s) for target {target.name!r}"
                    ),
                    evidence={
                        "signal": "low_confidence_only",
                        "hit_count": len(lc_only),
                        "min_confidence": lc_only[0][0],
                    },
                    metric_scope=f"reference:{ref_source.source_ref}",
                    suggested_count=None,
                    unit=None,
                    sample_ids=tuple(sid for _, sid in lc_only),
                    action=(
                        f"Review low-confidence samples for target {target.name!r} to identify "
                        f"ambiguous boundary cues."
                    ),
                )
            )

    # 4d. Contrast library gaps.
    contrast_library_version = (
        getattr(contrast_library, "version", None) if contrast_library is not None else None
    )
    if policy.min_contrasts:
        if contrast_library is None:
            unavailable_checks.append("contrast_gaps: contrast_library not provided")
            for target in ordered_targets:
                req_count = sum(1 for (t, _, _, _) in policy.min_contrasts if t == target.name)
                if req_count:
                    coverage[(target.name, "contrast_gaps")] = (0, req_count)
        else:
            for target in ordered_targets:
                req_count = sum(1 for (t, _, _, _) in policy.min_contrasts if t == target.name)
                if req_count:
                    coverage[(target.name, "contrast_gaps")] = (req_count, 0)

            for (target_name, lbl_a, lbl_b, tag), required in sorted(policy.min_contrasts.items()):
                target = target_map[target_name]
                needed_labels = {lbl_a, lbl_b}
                complete_group_ids: set[str] = set()

                for group in contrast_library.groups:
                    if group.target != target_name or tag not in group.tags:
                        continue
                    confirmed_labels: set[str] = set()
                    for ex in group.examples:
                        gold = ex.get(target.gold_field)
                        if gold not in target.labels:
                            continue
                        ex_meta = ex.get("metadata") if isinstance(ex.get("metadata"), Mapping) else {}
                        raw_trust = (
                            ex_meta.get("trust_by_target", {}).get(target_name)
                            if isinstance(ex_meta.get("trust_by_target"), Mapping)
                            else None
                        )
                        if raw_trust is not None:
                            trust_val = _validate_trust(raw_trust)
                            if trust_val in (
                                TrustStatus.SUSPECT,
                                TrustStatus.IN_REVIEW,
                                TrustStatus.INVALID,
                            ):
                                continue
                        confirmed_labels.add(gold)
                    if needed_labels <= confirmed_labels:
                        complete_group_ids.add(group.group_id)

                missing = max(0, required - len(complete_group_ids))
                if missing > 0:
                    hint = policy.collection_hints.get(
                        (target_name, lbl_a, lbl_b, tag)
                    ) or policy.collection_hints.get((target_name, lbl_b, lbl_a, tag))
                    unordered = (min(lbl_a, lbl_b), max(lbl_a, lbl_b))
                    collection_requests.append(
                        CollectionRequest(
                            kind=CollectionRequestKind.CONTRAST_GAP,
                            target=target_name,
                            reason=(
                                f"complete contrast groups for ({unordered[0]!r}, {unordered[1]!r}) "
                                f"with tag {tag!r}: {len(complete_group_ids)} < {required}"
                            ),
                            evidence={
                                "label_pair": unordered,
                                "tag": tag,
                                "complete_groups": len(complete_group_ids),
                                "min_contrasts": required,
                            },
                            metric_scope=(
                                f"contrast_library:{contrast_library_version or 'unversioned'}"
                            ),
                            suggested_count=missing,
                            unit="groups",
                            group_ids=tuple(sorted(complete_group_ids)),
                            action=hint
                            or (
                                f"Collect {missing} additional complete contrast group(s) tagged "
                                f"{tag!r} covering confirmed {unordered[0]!r} and {unordered[1]!r} "
                                f"examples for target {target_name!r}."
                            ),
                        )
                    )

    # 5. Build SampleSetResult (full pre-truncation memberships).
    members: list[SampleMembership] = []
    counts: Counter[tuple[str, str]] = Counter()
    unique_sample_ids: set[str] = set()

    for target in ordered_targets:
        for sid in sorted(examples_by_id):
            meta = metadata_by_id[sid]
            raw_trust_map = meta.get("trust_by_target")
            raw_trust = (
                raw_trust_map.get(target.name)
                if isinstance(raw_trust_map, Mapping)
                else None
            )
            trust = (
                _validate_trust(raw_trust).value
                if raw_trust is not None
                else TrustStatus.PENDING.value
            )

            # Carry authorized manual purpose tags; recompute machine tags fresh.
            manual_tags: set[str] = set()
            raw_tags_map = meta.get("tags_by_target")
            if isinstance(raw_tags_map, Mapping):
                raw_target_tags = raw_tags_map.get(target.name)
                if isinstance(raw_target_tags, (list, tuple, set, frozenset)):
                    for tag in raw_target_tags:
                        if isinstance(tag, str) and tag.strip() and tag not in MACHINE_TAGS:
                            manual_tags.add(tag)

            combined_tags = frozenset(manual_tags | sample_tags.get((sid, target.name), set()))
            if not combined_tags:
                continue

            # Include any metadata contrast group IDs alongside diagnostic group IDs.
            gids = set(sample_group_ids.get((sid, target.name), set()))
            for gkey in ("group_ids", "contrast_group_ids"):
                raw_gids = meta.get(gkey)
                if isinstance(raw_gids, (list, tuple, set, frozenset)):
                    for gid in raw_gids:
                        if isinstance(gid, str) and gid.strip():
                            gids.add(gid)

            members.append(
                SampleMembership(
                    sample_id=sid,
                    target=target.name,
                    trust=trust,
                    tags=combined_tags,
                    reasons=tuple(sample_reasons.get((sid, target.name), ())),
                    group_ids=tuple(sorted(gids)),
                )
            )
            unique_sample_ids.add(sid)
            for tag in combined_tags:
                counts[(target.name, tag)] += 1

    deduped_unavailable = tuple(dict.fromkeys(unavailable_checks))
    sample_sets = SampleSetResult(
        snapshot_ref=dataset_version,
        split=dataset.split,
        policy_version=policy.version,
        source_refs=source_refs,
        counts=dict(sorted(counts.items())),
        unique_samples=len(unique_sample_ids),
        coverage=dict(sorted(coverage.items())),
        unavailable_checks=deduped_unavailable,
        members=tuple(members),
        ref=None,
    )

    return DiagnosticReport(
        dataset_version=dataset_version,
        split=dataset.split,
        policy_version=policy.version,
        source_refs=source_refs,
        reference=effective_reference,
        contrast_library_version=contrast_library_version,
        review_items=truncated_review_items,
        review_counts_by_priority=review_counts_by_priority,
        output_issues=tuple(output_issues),
        collection_requests=tuple(collection_requests),
        sample_sets=sample_sets,
        unavailable_checks=deduped_unavailable,
        signal_coverage=dict(sorted(signal_coverage.items())),
        signal_unavailable_reasons=dict(sorted(signal_unavailable_reasons.items())),
    )
