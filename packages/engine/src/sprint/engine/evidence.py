"""Align diagnostic evidence without converting search predictions into reports."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import dspy

from . import metrics as _metrics
from ._contracts import ClassificationTarget, EvaluationDataset
from .metrics import EvaluationAccumulator, EvaluationReport, EvaluationStatistics
from .results import PredictionRecord, PredictionStatus, TargetSignal
from .sample_sets import (
    _parse_search_ref,
    _require_nonblank,
)

if TYPE_CHECKING:
    from .diagnostics import EvidenceSource


@dataclass(frozen=True)
class SearchEvidence:
    """Persisted candidate predictions from search on the validation split."""

    run_id: str
    candidate_id: str
    dataset_version: str
    records: tuple[PredictionRecord, ...]
    source_ref: str
    program_id: str | None = None
    model_profile_digest: str | None = None

    # Search candidates lack independent family provenance, even across runs.
    family_id: ClassVar[str] = "search"
    seen_sample_ids: ClassVar[frozenset[str]] = frozenset()

    def __post_init__(self) -> None:
        if _parse_search_ref(self.source_ref) != (self.run_id, self.candidate_id):
            raise ValueError("search source_ref does not match run_id and candidate_id")
        _require_nonblank(self.dataset_version, "dataset_version")
        if self.program_id is not None:
            _require_nonblank(self.program_id, "program_id")
        if self.model_profile_digest is not None:
            _require_nonblank(self.model_profile_digest, "model_profile_digest")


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


def _opt_float_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _validate_record_shape(record: PredictionRecord, candidate_id: str) -> None:
    """Check wire field types before equality (StrEnum == str and bool == int)."""
    if not isinstance(record, PredictionRecord):
        raise TypeError("expected PredictionRecord")
    if type(record.candidate_id) is not str or record.candidate_id != candidate_id:
        raise ValueError("record candidate_id mismatch")
    _require_nonblank(record.sample_id, "record.sample_id")
    if type(record.status) is not PredictionStatus:
        raise ValueError("record status must be a PredictionStatus")
    if not all(isinstance(m, Mapping) for m in (
        record.entity_ids, record.gold, record.predicted, record.target_scores,
    )):
        raise ValueError("invalid record mappings")
    if not all(type(v) in (int, float) and 0 <= v <= 1
               for v in (record.score, *record.target_scores.values())):
        raise ValueError("invalid score or target_scores")
    if not isinstance(record.call_ids, tuple) or any(type(v) is not str for v in record.call_ids):
        raise ValueError("invalid record call_ids")
    if record.rationale is not None and type(record.rationale) is not str:
        raise ValueError("invalid record rationale")
    if record.signals is not None and (
        not isinstance(record.signals, Mapping)
        or any(not isinstance(v, TargetSignal) for v in record.signals.values())
    ):
        raise ValueError("invalid record signals")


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


def align_sources(
    dataset: EvaluationDataset,
    examples_by_id: Mapping[str, dspy.Example],
    targets: Sequence[ClassificationTarget],
    sources: Sequence[EvidenceSource | SearchEvidence],
    *,
    expected_program_id: str | None = None,
    expected_model_profile_digest: str | None = None,
) -> tuple[_AlignedSource, ...]:
    aligned: list[_AlignedSource] = []
    seen_report_keys: set[tuple[str, str]] = set()
    expected_count = len(examples_by_id)

    if expected_program_id is not None:
        _require_nonblank(expected_program_id, "expected_program_id")
    if expected_model_profile_digest is not None:
        _require_nonblank(expected_model_profile_digest, "expected_model_profile_digest")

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
        if expected_program_id is not None and source.program_id != expected_program_id:
            raise ValueError(
                f"source {report_key!r} program_id {source.program_id!r} "
                f"does not match expected program_id {expected_program_id!r}"
            )
        if (
            expected_model_profile_digest is not None
            and source.model_profile_digest != expected_model_profile_digest
        ):
            raise ValueError(
                f"source {report_key!r} model_profile_digest {source.model_profile_digest!r} "
                f"does not match expected model_profile_digest {expected_model_profile_digest!r}"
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
            _validate_record_shape(rec, candidate_id)
            if rec.sample_id not in examples_by_id:
                raise ValueError(
                    f"record references unknown sample_id {rec.sample_id!r} in source {report_key!r}"
                )
            if rec.sample_id in records_by_id:
                raise ValueError(
                    f"duplicate prediction record for sample_id {rec.sample_id!r} in source {report_key!r}"
                )

            example = examples_by_id[rec.sample_id]
            if isinstance(source, SearchEvidence) and rec.entity_ids != (example.get("entity_ids") or {}):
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

        if not isinstance(source, SearchEvidence):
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


def select_reference(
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
