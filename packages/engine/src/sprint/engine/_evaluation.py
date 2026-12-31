"""Sample evaluation, replay validation, and bounded-batch dataset evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager, nullcontext
from types import MappingProxyType
from typing import Any, Literal

import dspy

from ._contracts import (
    ClassificationTarget,
    EvaluationDataset,
    EvaluationPolicy,
    InferenceSpec,
    RuntimeConfig,
    _validate_predictor_options,
)
from .metrics import (
    EvaluationAccumulator,
    EvaluationMetric,
    EvaluationReport,
    ObjectiveContext,
    ObjectiveMetric,
    PredictionBatch,
    PredictionSink,
    records_digest,
)
from .program import ClassificationJSONAdapter, validate_program_inputs
from .results import (
    PredictionInput,
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
    TargetSignal,
)
from .scoring import (
    AggregationContext,
    ExactMatchScorer,
    ScoringContext,
    ScoringResult,
    validate_scorer_output,
    validate_unit_score,
)

__all__ = [
    "DatasetEvaluator",
    "PredictionBatch",
    "PredictionSink",
    "SampleEvaluator",
    "prediction_input_from_record",
    "verify_reused_validation_records",
]


def _is_nonblank_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _coerce_status(value: Any, *, field: str = "status") -> PredictionStatus:
    if isinstance(value, PredictionStatus):
        return value
    if isinstance(value, str):
        try:
            return PredictionStatus(value)
        except ValueError as exc:
            raise ValueError(f"unknown prediction {field}: {value!r}") from exc
    raise ValueError(f"invalid prediction {field}: {value!r}")


def _validate_metric_name(metric: Any, *, kind: str) -> str:
    name = getattr(metric, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} must expose a nonblank string .name attribute, got {name!r}")
    return name


def _validate_custom_metric_value(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"additional metric {name!r} must return float or None, got {value!r}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"additional metric {name!r} returned non-finite value {value!r}")
    return result


def _validate_entity_ids(raw: Any, *, context_label: str) -> Mapping[str, str]:
    if raw is None:
        return MappingProxyType({})
    if not isinstance(raw, Mapping):
        raise TypeError(f"{context_label} entity_ids must be a mapping or None")
    frozen: dict[str, str] = {}
    for key, val in raw.items():
        if not _is_nonblank_str(key):
            raise ValueError(f"{context_label} entity_ids keys must be nonblank strings")
        if not isinstance(val, str):
            raise TypeError(
                f"{context_label} entity_ids[{key!r}] must be a string, got {val!r}"
            )
        frozen[key] = val
    return MappingProxyType(frozen)


def _validate_signals(
    signals: Mapping[str, TargetSignal] | None,
    targets_by_name: Mapping[str, ClassificationTarget],
) -> Mapping[str, TargetSignal] | None:
    if signals is None:
        return None
    if not isinstance(signals, Mapping):
        raise TypeError("signals must be a mapping of target name to TargetSignal or None")

    normalized: dict[str, TargetSignal] = {}
    for target_name, signal in signals.items():
        if target_name not in targets_by_name:
            raise ValueError(
                f"signals references unknown target {target_name!r}; "
                f"available targets: {sorted(targets_by_name)}"
            )
        if not isinstance(signal, TargetSignal):
            raise TypeError(
                f"signals[{target_name!r}] must be a TargetSignal, got {type(signal).__name__}"
            )
        if not _is_nonblank_str(signal.profile_id):
            raise ValueError(f"signals[{target_name!r}].profile_id must be a nonblank string")

        target = targets_by_name[target_name]
        reasons: list[str] = []
        if signal.unavailable_reason is not None:
            if not _is_nonblank_str(signal.unavailable_reason):
                raise ValueError(
                    f"signals[{target_name!r}].unavailable_reason must be a nonblank string or None"
                )
            reasons.append(signal.unavailable_reason)

        probs: Mapping[str, float] | None = None
        if signal.probabilities is not None:
            if isinstance(signal.probabilities, Mapping) and (
                set(signal.probabilities.keys()) == set(target.labels)
            ):
                parsed_probs: dict[str, float] = {}
                valid_probs = True
                for lbl, raw_p in signal.probabilities.items():
                    if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
                        valid_probs = False
                        break
                    p = float(raw_p)
                    if not math.isfinite(p) or p < 0.0:
                        valid_probs = False
                        break
                    parsed_probs[lbl] = p
                if valid_probs and math.isclose(
                    sum(parsed_probs.values()), 1.0, rel_tol=1e-6, abs_tol=1e-4
                ):
                    probs = MappingProxyType(parsed_probs)
                else:
                    reasons.append("invalid_probabilities")
            else:
                reasons.append("invalid_probabilities")

        conf: float | None = None
        if signal.confidence is not None:
            if isinstance(signal.confidence, bool) or not isinstance(
                signal.confidence, (int, float)
            ):
                reasons.append("invalid_confidence")
            else:
                c = float(signal.confidence)
                if math.isfinite(c) and 0.0 <= c <= 1.0:
                    conf = c
                else:
                    reasons.append("invalid_confidence")

        merged_reason = "; ".join(reasons) if reasons else None
        normalized[target_name] = TargetSignal(
            profile_id=signal.profile_id,
            probabilities=probs,
            confidence=conf,
            unavailable_reason=merged_reason,
        )

    return MappingProxyType(normalized)


def prediction_input_from_record(
    record: PredictionRecord,
    targets: Sequence[ClassificationTarget],
) -> PredictionInput:
    """Convert a ``PredictionRecord`` back into a normalized ``PredictionInput`` for replay."""
    if not isinstance(record, PredictionRecord):
        raise TypeError(f"expected PredictionRecord, got {type(record).__name__}")
    if not targets:
        raise ValueError("targets must be nonempty")

    target_tuple = tuple(targets)
    seen: set[str] = set()
    for target in target_tuple:
        if not isinstance(target, ClassificationTarget):
            raise TypeError("targets must contain ClassificationTarget instances")
        if target.name in seen:
            raise ValueError(f"duplicate target name: {target.name!r}")
        seen.add(target.name)

    if set(record.predicted.keys()) != seen:
        raise ValueError(
            f"record predicted keys {sorted(record.predicted.keys())} do not match "
            f"targets {sorted(seen)}"
        )

    has_any_value = any(record.predicted[t.name] is not None for t in target_tuple)
    if record.status != PredictionStatus.VALID and not has_any_value and record.rationale is None:
        prediction: dspy.Prediction | None = None
    else:
        fields: dict[str, Any] = {
            t.prediction_field: record.predicted[t.name] for t in target_tuple
        }
        if record.rationale is not None:
            fields["rationale"] = record.rationale
        prediction = dspy.Prediction(**fields)

    return PredictionInput(
        sample_id=record.sample_id,
        prediction=prediction,
        status=record.status,
        signals=record.signals,
    )


def _create_execution_context(
    *,
    task_lm: Any,
    task_adapter: Any,
    runtime: RuntimeConfig,
    control: Any,
    event_handler: Any,
    gateway: Any = None,
    model_id: str | None = None,
    inference: InferenceSpec | None = None,
    capabilities: Any = None,
) -> Any:
    from ._runtime import ExecutionContext

    kwargs: dict[str, Any] = {
        "task_lm": task_lm,
        "task_adapter": task_adapter,
        "runtime": runtime,
        "control": control,
        "event_handler": event_handler,
    }
    if gateway is not None:
        kwargs["gateway"] = gateway
    if model_id is not None:
        kwargs["task_model_id"] = model_id
    if inference is not None:
        kwargs["task_inference"] = inference
    if capabilities is not None:
        kwargs["task_capabilities"] = capabilities
    return ExecutionContext(**kwargs)


def _validate_dataset_examples(
    dataset: EvaluationDataset,
    targets: Sequence[ClassificationTarget],
) -> tuple[tuple[dspy.Example, ...], dict[str, dspy.Example]]:
    if not isinstance(dataset, EvaluationDataset):
        raise TypeError(
            f"dataset must be an EvaluationDataset, got {type(dataset).__name__}"
        )
    if not _is_nonblank_str(dataset.split):
        raise ValueError("dataset.split must be a nonblank string")
    if dataset.version is not None and not _is_nonblank_str(dataset.version):
        raise ValueError("dataset.version must be a nonblank string or None")
    if not dataset.examples:
        raise ValueError("dataset.examples must be nonempty")

    examples = tuple(dataset.examples)
    by_id: dict[str, dspy.Example] = {}
    for idx, example in enumerate(examples):
        if not isinstance(example, dspy.Example):
            raise TypeError(
                f"dataset.examples[{idx}] must be a dspy.Example, got {type(example).__name__}"
            )
        if "sample_id" not in example or not _is_nonblank_str(example["sample_id"]):
            raise ValueError(
                f"dataset.examples[{idx}] must have a nonblank string sample_id"
            )
        sample_id = example["sample_id"]
        if sample_id in by_id:
            raise ValueError(f"duplicate sample_id in dataset: {sample_id!r}")

        raw_entity_ids = example.get("entity_ids", None)
        entity_ids = _validate_entity_ids(
            raw_entity_ids, context_label=f"dataset sample {sample_id!r}"
        )

        for group_key in dataset.group_by:
            if not _is_nonblank_str(group_key):
                raise ValueError("dataset.group_by keys must be nonblank strings")
            group_val = entity_ids.get(group_key)
            if group_val is None and group_key in example:
                group_val = example[group_key]
            if not _is_nonblank_str(group_val):
                raise ValueError(
                    f"sample {sample_id!r} missing nonblank group_by key {group_key!r}"
                )

        input_keys: set[str] = set(getattr(example, "_input_keys", None) or ())
        for target in targets:
            if target.gold_field in input_keys:
                raise ValueError(
                    f"sample {sample_id!r} leaks gold field {target.gold_field!r} into inputs"
                )
            if target.gold_field not in example:
                raise ValueError(
                    f"sample {sample_id!r} missing gold field {target.gold_field!r} "
                    f"for target {target.name!r}"
                )
            gold_val = example[target.gold_field]
            if not isinstance(gold_val, str) or gold_val not in target.labels:
                raise ValueError(
                    f"sample {sample_id!r} has invalid gold label {gold_val!r} "
                    f"for target {target.name!r}"
                )

        by_id[sample_id] = example

    return examples, by_id


def _is_finite_real(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def verify_reused_validation_records(
    dataset: EvaluationDataset,
    targets: Sequence[ClassificationTarget],
    evaluation: EvaluationPolicy,
    records: Sequence[PredictionRecord],
    *,
    expected_digest: str | None = None,
) -> tuple[PredictionRecord, ...]:
    """Verify reused validation ``PredictionRecord``s offline with zero LM calls.

    Validates split isolation (``INV-001``), optional ``records_digest``, exact
    ``sample_id``/gold/``entity_ids`` alignment, and deterministic ``SampleEvaluator``
    re-scoring and objective computation (``INV-008``). Returns records ordered
    canonically to match ``dataset.examples``.
    """
    evaluator = SampleEvaluator(targets, evaluation)
    if not isinstance(dataset, EvaluationDataset):
        raise TypeError(
            f"dataset must be an EvaluationDataset, got {type(dataset).__name__}"
        )
    if dataset.split != "validation":
        raise ValueError(
            f"reused validation records require split='validation', got {dataset.split!r}"
        )
    examples, examples_by_id = _validate_dataset_examples(dataset, evaluator.targets)

    record_tuple = tuple(records)
    if not record_tuple:
        raise ValueError("reused validation records must be nonempty")
    for idx, rec in enumerate(record_tuple):
        if not isinstance(rec, PredictionRecord):
            raise TypeError(
                f"records[{idx}] must be a PredictionRecord, got {type(rec).__name__}"
            )
        if not _is_nonblank_str(rec.sample_id):
            raise ValueError(f"records[{idx}].sample_id must be a nonblank string")

    if expected_digest is not None:
        if not _is_nonblank_str(expected_digest):
            raise ValueError("expected_digest must be a nonblank string or None")
        actual_digest = records_digest(record_tuple)
        if actual_digest != expected_digest:
            raise ValueError(
                f"reused validation records_digest mismatch: "
                f"expected {expected_digest!r}, got {actual_digest!r}"
            )

    records_by_id: dict[str, PredictionRecord] = {}
    for rec in record_tuple:
        if rec.sample_id in records_by_id:
            raise ValueError(
                f"duplicate sample_id in reused validation records: {rec.sample_id!r}"
            )
        records_by_id[rec.sample_id] = rec

    expected_ids = set(examples_by_id.keys())
    actual_ids = set(records_by_id.keys())
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(
            f"reused validation sample_id coverage mismatch "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )

    target_names = {t.name for t in evaluator.targets}
    canonical: list[PredictionRecord] = []
    for example in examples:
        sid = example["sample_id"]
        rec = records_by_id[sid]

        expected_entity_ids = _validate_entity_ids(
            example.get("entity_ids", None), context_label=f"dataset sample {sid!r}"
        )
        if not isinstance(rec.entity_ids, Mapping) or dict(rec.entity_ids) != dict(
            expected_entity_ids
        ):
            raise ValueError(
                f"entity_ids mismatch for reused validation sample {sid!r}"
            )

        if not isinstance(rec.gold, Mapping) or set(rec.gold.keys()) != target_names:
            raise ValueError(
                f"gold target keys mismatch for reused validation sample {sid!r}"
            )
        for target in evaluator.targets:
            expected_gold = example[target.gold_field]
            if rec.gold[target.name] != expected_gold:
                raise ValueError(
                    f"gold label mismatch for reused validation sample {sid!r} "
                    f"target {target.name!r}: record has {rec.gold[target.name]!r}, "
                    f"dataset has {expected_gold!r}"
                )

        pred_input = prediction_input_from_record(rec, evaluator.targets)
        recomputed = evaluator.evaluate(
            example,
            pred_input.prediction,
            status=pred_input.status,
            candidate_id=rec.candidate_id,
            signals=pred_input.signals,
        )

        if recomputed.status != rec.status:
            raise ValueError(
                f"status mismatch for reused validation sample {sid!r}: "
                f"stored {rec.status!r}, recomputed {recomputed.status!r}"
            )
        if not isinstance(rec.predicted, Mapping) or dict(recomputed.predicted) != dict(
            rec.predicted
        ):
            raise ValueError(
                f"predicted label mismatch for reused validation sample {sid!r}"
            )
        if not isinstance(rec.target_scores, Mapping) or set(
            rec.target_scores.keys()
        ) != set(recomputed.target_scores.keys()):
            raise ValueError(
                f"target_scores keys mismatch for reused validation sample {sid!r}"
            )
        for target_name, expected_score in recomputed.target_scores.items():
            stored_score = rec.target_scores[target_name]
            if not _is_finite_real(stored_score) or not math.isclose(
                float(stored_score), expected_score, rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(
                    f"target_scores mismatch for reused validation sample {sid!r} "
                    f"target {target_name!r}: stored {stored_score!r}, "
                    f"recomputed {expected_score!r}"
                )
        if not _is_finite_real(rec.score) or not math.isclose(
            float(rec.score), recomputed.score, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"score mismatch for reused validation sample {sid!r}: "
                f"stored {rec.score!r}, recomputed {recomputed.score!r}"
            )

        # Verify objective contributions are deterministically well-formed under policy.
        evaluator.objectives(recomputed, example=example, prediction=pred_input.prediction)
        canonical.append(rec)

    return tuple(canonical)


class SampleEvaluator:
    """Stateless per-sample validator, scorer, aggregator, and objective contributor."""

    def __init__(
        self,
        targets: Sequence[ClassificationTarget],
        evaluation: EvaluationPolicy | None = None,
    ) -> None:
        if not targets:
            raise ValueError("SampleEvaluator requires at least one ClassificationTarget")
        target_tuple = tuple(targets)
        targets_by_name: dict[str, ClassificationTarget] = {}
        for target in target_tuple:
            if not isinstance(target, ClassificationTarget):
                raise TypeError("targets must contain ClassificationTarget instances")
            if target.name in targets_by_name:
                raise ValueError(f"duplicate target name: {target.name!r}")
            targets_by_name[target.name] = target

        policy = EvaluationPolicy() if evaluation is None else evaluation
        if not isinstance(policy, EvaluationPolicy):
            raise TypeError(
                f"evaluation must be an EvaluationPolicy or None, got {type(policy).__name__}"
            )
        if not isinstance(policy.scorers, Mapping):
            raise TypeError("EvaluationPolicy.scorers must be a mapping")

        unknown_scorers = sorted(set(policy.scorers.keys()) - set(targets_by_name.keys()))
        if unknown_scorers:
            raise ValueError(f"scorers configured for unknown targets: {unknown_scorers}")

        resolved_scorers: dict[str, Any] = {}
        for target in target_tuple:
            scorer = policy.scorers.get(target.name, ExactMatchScorer())
            if not callable(scorer):
                raise TypeError(f"scorer for target {target.name!r} must be callable")
            validate_for_target = getattr(scorer, "validate_for_target", None)
            if callable(validate_for_target):
                validate_for_target(target)
            resolved_scorers[target.name] = scorer

        if len(target_tuple) > 1 and policy.aggregator is None:
            raise ValueError("multi-target evaluation requires an explicit aggregator")
        if policy.aggregator is not None:
            if not callable(policy.aggregator):
                raise TypeError("EvaluationPolicy.aggregator must be callable")
            validate_targets = getattr(policy.aggregator, "validate_targets", None)
            if callable(validate_targets):
                validate_targets(target_tuple)

        objectives_by_name: dict[str, Any] = {}
        validated_objectives: list[Any] = []
        for objective in policy.objectives:
            if not isinstance(objective, ObjectiveMetric):
                raise TypeError(
                    f"objective {objective!r} must implement ObjectiveMetric "
                    "(requires .name, .compute, and .contribution)"
                )
            name = _validate_metric_name(objective, kind="objective")
            if name in objectives_by_name:
                raise ValueError(f"duplicate objective name: {name!r}")
            validate_targets = getattr(objective, "validate_targets", None)
            if callable(validate_targets):
                validate_targets(targets_by_name)
            objectives_by_name[name] = objective
            validated_objectives.append(objective)

        additional_by_name: dict[str, Any] = {}
        validated_additional: list[Any] = []
        for metric in policy.additional_metrics:
            if not isinstance(metric, EvaluationMetric):
                raise TypeError(
                    f"additional metric {metric!r} must implement EvaluationMetric "
                    "(requires .name and .compute)"
                )
            name = _validate_metric_name(metric, kind="additional_metric")
            if name in additional_by_name:
                raise ValueError(f"duplicate additional metric name: {name!r}")
            if name in objectives_by_name and objectives_by_name[name] != metric:
                raise ValueError(
                    f"additional metric name {name!r} conflicts with a different objective"
                )
            validate_targets = getattr(metric, "validate_targets", None)
            if callable(validate_targets):
                validate_targets(targets_by_name)
            additional_by_name[name] = metric
            validated_additional.append(metric)

        self.targets: tuple[ClassificationTarget, ...] = target_tuple
        self.evaluation: EvaluationPolicy = policy
        self._targets_by_name: Mapping[str, ClassificationTarget] = MappingProxyType(targets_by_name)
        self._scorers: Mapping[str, Any] = MappingProxyType(resolved_scorers)
        self._objectives: tuple[Any, ...] = tuple(validated_objectives)
        self._additional_metrics: tuple[Any, ...] = tuple(validated_additional)

    def _validate_normalized_prediction(
        self,
        pred: dspy.Prediction | None,
        declared_status: PredictionStatus,
    ) -> dict[str, str | None]:
        if pred is not None and not isinstance(pred, dspy.Prediction):
            raise TypeError(
                f"pred must be a dspy.Prediction or None, got {type(pred).__name__}"
            )
        pred_map: dict[str, str | None] = {}
        for target in self.targets:
            if pred is None or target.prediction_field not in pred:
                raw_val = None
            else:
                raw_val = pred[target.prediction_field]
            if raw_val is not None and (
                not isinstance(raw_val, str) or raw_val not in target.labels
            ):
                raise ValueError(
                    f"prediction for target {target.name!r} is not normalized: "
                    f"got {raw_val!r}, expected one of {target.labels} or None"
                )
            pred_map[target.name] = raw_val

        all_valid = all(pred_map[t.name] is not None for t in self.targets)
        if (declared_status == PredictionStatus.VALID) != all_valid:
            raise ValueError(
                f"status {declared_status.value!r} is inconsistent with predicted labels "
                f"{pred_map!r}"
            )
        return pred_map

    def _resolve_status_and_predictions(
        self,
        pred: dspy.Prediction | None,
        explicit_status: PredictionStatus | None,
    ) -> tuple[PredictionStatus, dict[str, str | None]]:
        if explicit_status is not None:
            resolved_status = _coerce_status(explicit_status)
            if (
                pred is not None
                and isinstance(pred, dspy.Prediction)
                and "output_status" in pred
                and pred["output_status"] is not None
            ):
                embedded = _coerce_status(pred["output_status"], field="output_status")
                if embedded != resolved_status:
                    raise ValueError(
                        f"explicit status {resolved_status.value!r} disagrees with "
                        f"pred.output_status {embedded.value!r}"
                    )
            pred_map = self._validate_normalized_prediction(pred, resolved_status)
            return resolved_status, pred_map

        if pred is None:
            return PredictionStatus.FORMAT_ERROR, {t.name: None for t in self.targets}

        if not isinstance(pred, dspy.Prediction):
            raise TypeError(
                f"pred must be a dspy.Prediction or None, got {type(pred).__name__}"
            )

        if "output_status" in pred and pred["output_status"] is not None:
            declared = _coerce_status(pred["output_status"], field="output_status")
            pred_map = self._validate_normalized_prediction(pred, declared)
            return declared, pred_map

        pred_map = {}
        has_missing = False
        has_invalid = False
        for target in self.targets:
            if target.prediction_field not in pred or pred[target.prediction_field] is None:
                has_missing = True
                pred_map[target.name] = None
            else:
                raw_val = pred[target.prediction_field]
                if not isinstance(raw_val, str) or raw_val not in target.labels:
                    has_invalid = True
                    pred_map[target.name] = None
                else:
                    pred_map[target.name] = raw_val

        if has_missing:
            return PredictionStatus.MISSING_LABEL, pred_map
        if has_invalid:
            return PredictionStatus.INVALID_LABEL, pred_map
        return PredictionStatus.VALID, pred_map

    def _merge_confidence_signals(
        self,
        pred: dspy.Prediction | None,
        signals: Mapping[str, TargetSignal] | None,
        profile_id: str | None,
    ) -> Mapping[str, TargetSignal] | None:
        if pred is None or not isinstance(pred, dspy.Prediction):
            return signals

        pred_profile = pred.get("profile_id", None)
        resolved_profile = (
            profile_id
            if _is_nonblank_str(profile_id)
            else pred_profile
            if _is_nonblank_str(pred_profile)
            else "self_reported"
        )
        assert isinstance(resolved_profile, str)

        merged: dict[str, TargetSignal] | None = None
        single_target = len(self.targets) == 1
        for target in self.targets:
            if single_target:
                candidates = (f"{target.name}_confidence", "confidence")
            else:
                candidates = (f"{target.name}_confidence", f"{target.prediction_field}_confidence")

            raw_conf: Any = None
            found = False
            for field_name in candidates:
                if field_name in pred:
                    val = pred[field_name]
                    if val is not None:
                        raw_conf = val
                        found = True
                    break
            if not found:
                continue

            if merged is None:
                if signals is not None and not isinstance(signals, Mapping):
                    return signals
                merged = dict(signals) if signals is not None else {}

            existing = merged.get(target.name)
            if existing is not None:
                if isinstance(existing, TargetSignal) and existing.confidence is None:
                    merged[target.name] = TargetSignal(
                        profile_id=existing.profile_id,
                        probabilities=existing.probabilities,
                        confidence=raw_conf,
                        unavailable_reason=existing.unavailable_reason,
                    )
            else:
                merged[target.name] = TargetSignal(
                    profile_id=resolved_profile,
                    probabilities=None,
                    confidence=raw_conf,
                    unavailable_reason=None,
                )

        return merged if merged is not None else signals

    def evaluate(
        self,
        gold: dspy.Example,
        pred: dspy.Prediction | None,
        *,
        status: PredictionStatus | None = None,
        candidate_id: str = "0",
        signals: Mapping[str, TargetSignal] | None = None,
        profile_id: str | None = None,
    ) -> PredictionRecord:
        """Validate, score, and aggregate one sample prediction into a ``PredictionRecord``."""
        if not isinstance(gold, dspy.Example):
            raise TypeError(f"gold must be a dspy.Example, got {type(gold).__name__}")
        if not _is_nonblank_str(candidate_id):
            raise ValueError(f"candidate_id must be a nonblank string, got {candidate_id!r}")

        if "sample_id" in gold:
            raw_sample_id = gold["sample_id"]
            if not _is_nonblank_str(raw_sample_id):
                raise ValueError(f"gold.sample_id must be a nonblank string, got {raw_sample_id!r}")
            sample_id = raw_sample_id
        else:
            sample_id = ""

        raw_entity_ids = gold.get("entity_ids", None)
        entity_ids = _validate_entity_ids(
            raw_entity_ids, context_label=f"sample {sample_id!r}"
        )

        input_keys: set[str] = set(getattr(gold, "_input_keys", None) or ())
        gold_map: dict[str, str] = {}
        for target in self.targets:
            if target.gold_field in input_keys:
                raise ValueError(
                    f"gold field {target.gold_field!r} for target {target.name!r} "
                    f"must not be included in example inputs"
                )
            if target.gold_field not in gold:
                raise ValueError(
                    f"sample {sample_id!r} missing gold field {target.gold_field!r} "
                    f"for target {target.name!r}"
                )
            gold_val = gold[target.gold_field]
            if not isinstance(gold_val, str) or gold_val not in target.labels:
                raise ValueError(
                    f"sample {sample_id!r} has invalid gold label {gold_val!r} "
                    f"for target {target.name!r} (expected one of {target.labels})"
                )
            gold_map[target.name] = gold_val

        resolved_status, pred_map = self._resolve_status_and_predictions(pred, status)
        combined_signals = self._merge_confidence_signals(pred, signals, profile_id)
        frozen_signals = _validate_signals(combined_signals, self._targets_by_name)

        if resolved_status != PredictionStatus.VALID:
            target_scores = {t.name: 0.0 for t in self.targets}
            overall_score = 0.0
        else:
            assert pred is not None
            target_scores = {}
            for target in self.targets:
                pred_label = pred_map[target.name]
                assert pred_label is not None
                ctx = ScoringContext(
                    example=gold,
                    prediction=pred,
                    target=target,
                    gold_label=gold_map[target.name],
                    predicted_label=pred_label,
                )
                raw_score = self._scorers[target.name](ctx)
                target_scores[target.name] = validate_scorer_output(
                    raw_score,
                    gold_label=gold_map[target.name],
                    predicted_label=pred_label,
                    source=f"scorer[{target.name!r}]",
                )

            if self.evaluation.aggregator is None:
                overall_score = target_scores[self.targets[0].name]
            else:
                agg_ctx = AggregationContext(
                    example=gold,
                    prediction=pred,
                    scores=MappingProxyType(target_scores),
                )
                overall_score = validate_unit_score(
                    self.evaluation.aggregator(agg_ctx),
                    source="aggregator",
                )

        rationale: str | None = None
        call_ids: tuple[str, ...] = ()
        if pred is not None:
            if "rationale" in pred and isinstance(pred["rationale"], str):
                rationale = pred["rationale"]
            if "call_ids" in pred and pred["call_ids"] is not None:
                raw_calls = pred["call_ids"]
                if isinstance(raw_calls, (tuple, list)) and all(
                    isinstance(c, str) for c in raw_calls
                ):
                    call_ids = tuple(raw_calls)

        return PredictionRecord(
            candidate_id=candidate_id,
            sample_id=sample_id,
            entity_ids=entity_ids,
            gold=MappingProxyType(gold_map),
            predicted=MappingProxyType(pred_map),
            status=resolved_status,
            score=overall_score,
            target_scores=MappingProxyType(target_scores),
            call_ids=call_ids,
            rationale=rationale,
            signals=frozen_signals,
        )

    def objectives(
        self,
        record: PredictionRecord,
        *,
        example: dspy.Example | None = None,
        prediction: dspy.Prediction | None = None,
    ) -> dict[str, float]:
        """Compute per-sample objective contributions, omitting inapplicable (``None``) keys."""
        if not isinstance(record, PredictionRecord):
            raise TypeError(f"expected PredictionRecord, got {type(record).__name__}")
        if not self._objectives:
            return {}

        scoring_result = ScoringResult(
            score=record.score,
            target_scores=record.target_scores,
            status=record.status,
        )

        if example is None:
            ex_fields: dict[str, Any] = {
                "sample_id": record.sample_id,
                "entity_ids": dict(record.entity_ids),
            }
            for target in self.targets:
                ex_fields[target.gold_field] = record.gold[target.name]
            example = dspy.Example(**ex_fields)

        if prediction is None:
            has_any_pred = any(record.predicted.get(t.name) is not None for t in self.targets)
            if record.status == PredictionStatus.VALID or has_any_pred or record.rationale is not None:
                pred_fields: dict[str, Any] = {
                    t.prediction_field: record.predicted[t.name] for t in self.targets
                }
                if record.rationale is not None:
                    pred_fields["rationale"] = record.rationale
                prediction = dspy.Prediction(**pred_fields)

        ctx = ObjectiveContext(
            example=example,
            prediction=prediction,
            scoring_result=scoring_result,
            record=record,
        )

        contributions: dict[str, float] = {}
        for objective in self._objectives:
            value = objective.contribution(ctx)
            if value is not None:
                contributions[objective.name] = validate_unit_score(
                    value, source=f"objective {objective.name!r}"
                )
        return contributions


class DatasetEvaluator:
    """Standalone dataset evaluator supporting live program evaluation and prediction replay."""

    def __init__(
        self,
        targets: Sequence[ClassificationTarget],
        evaluation: EvaluationPolicy | None = None,
        *,
        task_lm: Any = None,
        task_adapter: Any = None,
        gateway: Any = None,
        model_id: str | None = None,
        inference: InferenceSpec | None = None,
        capabilities: Any = None,
        runtime: RuntimeConfig | None = None,
        event_handler: Any = None,
        prediction_sink: PredictionSink | None = None,
        batch_size: int = 100,
        profile_id: str | None = None,
    ) -> None:
        if task_lm is not None and model_id is not None:
            raise ValueError("provide either task_lm or model_id, not both")
        if model_id is not None and not _is_nonblank_str(model_id):
            raise ValueError("model_id must be a nonblank string or None")
        if inference is not None and not isinstance(inference, InferenceSpec):
            raise TypeError(
                f"inference must be an InferenceSpec or None, got {type(inference).__name__}"
            )
        if model_id is not None and gateway is None:
            raise ValueError("gateway is required when model_id is provided")
        self.sample_evaluator = SampleEvaluator(targets, evaluation)
        self.targets: tuple[ClassificationTarget, ...] = self.sample_evaluator.targets
        self.evaluation: EvaluationPolicy = self.sample_evaluator.evaluation
        self.task_lm = task_lm
        self.task_adapter = task_adapter
        self.gateway = gateway
        self.model_id = model_id
        self.inference = inference
        self.capabilities = capabilities
        self.runtime = RuntimeConfig() if runtime is None else runtime
        if not isinstance(self.runtime, RuntimeConfig):
            raise TypeError(
                f"runtime must be a RuntimeConfig or None, got {type(self.runtime).__name__}"
            )
        self.event_handler = event_handler
        if prediction_sink is not None and not isinstance(prediction_sink, PredictionSink):
            raise TypeError("prediction_sink must implement PredictionSink (.write(batch))")
        self.prediction_sink = prediction_sink
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        if profile_id is not None and not _is_nonblank_str(profile_id):
            raise ValueError("profile_id must be a nonblank string or None")
        self.profile_id = profile_id

    def _resolve_candidate_ref(
        self,
        candidate_ref: tuple[str, str] | None,
    ) -> tuple[str | None, str]:
        if candidate_ref is None:
            return None, "0"
        if not isinstance(candidate_ref, tuple) or len(candidate_ref) != 2:
            raise ValueError("candidate_ref must be a (search_run_id, candidate_id) 2-tuple or None")
        search_run_id, candidate_id = candidate_ref
        if search_run_id is not None and not _is_nonblank_str(search_run_id):
            raise ValueError("candidate_ref search_run_id must be a nonblank string or None")
        if not _is_nonblank_str(candidate_id):
            raise ValueError("candidate_ref candidate_id must be a nonblank string")
        return search_run_id, candidate_id

    def _validate_dataset(
        self,
        dataset: EvaluationDataset,
    ) -> tuple[tuple[dspy.Example, ...], dict[str, dspy.Example]]:
        return _validate_dataset_examples(dataset, self.targets)

    def _validate_replay_predictions(
        self,
        predictions: Iterable[PredictionInput],
        expected_ids: Mapping[str, dspy.Example],
    ) -> dict[str, PredictionInput]:
        by_id: dict[str, PredictionInput] = {}
        for item in predictions:
            if not isinstance(item, PredictionInput):
                raise TypeError(
                    f"predictions must contain PredictionInput instances, "
                    f"got {type(item).__name__}"
                )
            if not _is_nonblank_str(item.sample_id):
                raise ValueError("PredictionInput.sample_id must be a nonblank string")
            if item.sample_id in by_id:
                raise ValueError(f"duplicate prediction sample_id: {item.sample_id!r}")
            status = _coerce_status(item.status)
            self.sample_evaluator._resolve_status_and_predictions(item.prediction, status)
            _validate_signals(item.signals, self.sample_evaluator._targets_by_name)
            by_id[item.sample_id] = item

        expected_keys = set(expected_ids.keys())
        actual_keys = set(by_id.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"prediction coverage mismatch (missing={missing[:5]}, extra={extra[:5]})"
            )
        return by_id

    def _validate_program(
        self,
        program: dspy.Module,
        examples: tuple[dspy.Example, ...],
        *,
        profiled: bool = False,
    ) -> None:
        if not isinstance(program, dspy.Module):
            return
        if getattr(program, "lm", None) is not None:
            raise ValueError("program must not have an explicitly bound LM")
        for name, predictor in program.named_predictors():
            if getattr(predictor, "lm", None) is not None:
                raise ValueError(
                    f"predictor {name!r} must not have an explicitly bound LM"
                )
            if profiled:
                _validate_predictor_options(predictor.config)
        for example in examples:
            if getattr(example, "_input_keys", None) is None:
                raise ValueError(
                    f"sample {example['sample_id']!r} must set inputs via .with_inputs(...) "
                    "before program evaluation"
                )
            validate_program_inputs(program, dict(example.inputs()))

    def _run_program_batch(
        self,
        batch_examples: tuple[dspy.Example, ...],
        *,
        program: dspy.Module,
        candidate_id: str,
        context: Any,
        predict: Callable[..., dspy.Prediction],
        max_workers: int,
        profile_id: str | None,
    ) -> list[PredictionRecord]:
        def eval_one(row: dspy.Example) -> PredictionRecord:
            context.check()
            pred = predict(program, row)
            return self.sample_evaluator.evaluate(
                row, pred, candidate_id=candidate_id, profile_id=profile_id
            )

        if max_workers <= 1 or len(batch_examples) <= 1:
            return [eval_one(row) for row in batch_examples]

        ordered: list[PredictionRecord | None] = [None] * len(batch_examples)
        first_error: BaseException | None = None
        worker_count = min(max_workers, len(batch_examples))

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(eval_one, row): idx
                for idx, row in enumerate(batch_examples)
            }
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                idx = futures[future]
                exc = future.exception()
                if exc is not None:
                    if first_error is None:
                        first_error = exc
                        for pending in futures:
                            pending.cancel()
                else:
                    ordered[idx] = future.result()

        if first_error is not None:
            raise first_error

        records: list[PredictionRecord] = []
        for idx, rec in enumerate(ordered):
            if rec is None:
                raise RuntimeError(
                    f"missing evaluation result at batch slot {idx} for "
                    f"sample {batch_examples[idx]['sample_id']!r}"
                )
            records.append(rec)
        return records

    def _evaluate(
        self,
        dataset: EvaluationDataset,
        *,
        program: dspy.Module | None = None,
        predictions: Iterable[PredictionInput] | None = None,
        candidate_ref: tuple[str, str] | None = None,
        context: Any,
    ) -> EvaluationReport:
        """Internal evaluation runner used by both ``DatasetEvaluator`` and the engine."""
        if context is None:
            raise ValueError("context is required")
        context.check()

        if (program is None) == (predictions is None):
            raise ValueError("exactly one of program or predictions must be provided")
        if program is not None and not callable(program):
            raise TypeError("program must be callable")

        prediction_source: Literal["program", "replay"] = (
            "program" if program is not None else "replay"
        )
        search_run_id, candidate_id = self._resolve_candidate_ref(candidate_ref)
        examples, by_id = self._validate_dataset(dataset)
        ctx_task_model_id = getattr(context, "task_model_id", None)
        binding: AbstractContextManager[
            tuple[Callable[..., dspy.Prediction] | None, Callable[[], RuntimeStatistics]]
        ]
        if program is not None:
            profiled = isinstance(ctx_task_model_id, str)
            self._validate_program(program, examples, profiled=profiled)
            adapter = getattr(context, "task_adapter", None)
            if isinstance(program, dspy.Module) and (profiled or adapter is None):
                adapter = ClassificationJSONAdapter.for_program(program, self.targets)
            bind = getattr(context, "bind_evaluation", None)
            if callable(bind):
                binding = bind(candidate_id, adapter)
            else:
                # Preserve the original injected-context predict(program, row) contract.
                if adapter is not None and getattr(context, "task_adapter", None) is None:
                    context.task_adapter = adapter
                binding = nullcontext((context.predict, context.statistics))
        else:
            # Replay never resolves an LM, even on a context with previous online work.
            binding = nullcontext((None, RuntimeStatistics))

        replay_by_id: dict[str, PredictionInput] | None = None
        if predictions is not None:
            replay_by_id = self._validate_replay_predictions(predictions, by_id)

        effective_profile_id = (
            ctx_task_model_id
            or self.profile_id
            or self.model_id
            or getattr(context, "profile_id", None)
        )

        max_workers = self.runtime.evaluation_num_threads or self.runtime.num_threads
        accumulator = EvaluationAccumulator(self.targets)
        kept_records: list[PredictionRecord] | None = (
            None if self.prediction_sink is not None else []
        )

        with binding as (predict, report_statistics):
            for batch_index, start in enumerate(range(0, len(examples), self.batch_size)):
                context.check()
                batch_examples = examples[start : start + self.batch_size]

                if program is not None:
                    assert predict is not None
                    batch_records = self._run_program_batch(
                        batch_examples,
                        program=program,
                        candidate_id=candidate_id,
                        context=context,
                        predict=predict,
                        max_workers=max_workers,
                        profile_id=effective_profile_id,
                    )
                else:
                    assert replay_by_id is not None
                    batch_records = []
                    for row in batch_examples:
                        item = replay_by_id[row["sample_id"]]
                        rec = self.sample_evaluator.evaluate(
                            row,
                            item.prediction,
                            status=item.status,
                            candidate_id=candidate_id,
                            signals=item.signals,
                            profile_id=effective_profile_id,
                        )
                        batch_records.append(rec)

                expected_batch_ids = tuple(row["sample_id"] for row in batch_examples)
                actual_batch_ids = tuple(rec.sample_id for rec in batch_records)
                if actual_batch_ids != expected_batch_ids:
                    raise RuntimeError(
                        f"batch {batch_index} sample_id ordering mismatch: "
                        f"expected {expected_batch_ids[:5]}, got {actual_batch_ids[:5]}"
                    )

                context.check()
                if self.prediction_sink is not None:
                    batch = PredictionBatch(
                        run_id=context.run_id,
                        search_run_id=search_run_id,
                        candidate_id=candidate_id,
                        dataset_version=dataset.version,
                        split=dataset.split,
                        batch_index=batch_index,
                        records=tuple(batch_records),
                    )
                    self.prediction_sink.write(batch)
                else:
                    assert kept_records is not None
                    kept_records.extend(batch_records)
                accumulator.update(batch_records)
            runtime_stats = report_statistics()

        context.check()

        if accumulator.total_count != len(examples):
            raise RuntimeError(
                f"incomplete evaluation coverage: evaluated {accumulator.total_count} "
                f"of {len(examples)} examples"
            )

        final_records = None if kept_records is None else tuple(kept_records)
        statistics = accumulator.finalize(records=final_records)

        custom_metrics: dict[str, float | None] = {}
        for metric in self.sample_evaluator._additional_metrics:
            raw_value = metric.compute(statistics)
            custom_metrics[metric.name] = _validate_custom_metric_value(
                raw_value, name=metric.name
            )

        if not isinstance(runtime_stats, RuntimeStatistics):
            raise TypeError(
                f"context.statistics() must return RuntimeStatistics, "
                f"got {type(runtime_stats).__name__}"
            )

        return EvaluationReport(
            run_id=context.run_id,
            search_run_id=search_run_id,
            candidate_id=candidate_id,
            prediction_source=prediction_source,
            dataset_version=dataset.version,
            split=dataset.split,
            total_count=statistics.total_count,
            valid_count=statistics.valid_count,
            invalid_count=statistics.invalid_count,
            valid_output_rate=statistics.valid_output_rate,
            mean_score=statistics.mean_score,
            exact_match_accuracy=statistics.exact_match_accuracy,
            targets=statistics.targets,
            custom_metrics=MappingProxyType(custom_metrics),
            runtime_statistics=runtime_stats,
            records=final_records,
            records_digest=accumulator.records_digest(),
        )

    def evaluate(
        self,
        program: dspy.Module,
        dataset: EvaluationDataset,
        *,
        candidate_ref: tuple[str, str] | None = None,
        control: Any = None,
        gateway: Any = None,
        model_id: str | None = None,
        inference: InferenceSpec | None = None,
        capabilities: Any = None,
    ) -> EvaluationReport:
        """Evaluate a classification program over a labeled ``EvaluationDataset``."""
        resolved_gateway = self.gateway if gateway is None else gateway
        resolved_model_id = self.model_id if model_id is None else model_id
        resolved_inference = self.inference if inference is None else inference
        resolved_capabilities = self.capabilities if capabilities is None else capabilities
        resolved_task_lm = None if resolved_model_id is not None else self.task_lm
        if model_id is not None and self.task_lm is not None:
            raise ValueError("cannot pass model_id when DatasetEvaluator has task_lm")
        context = _create_execution_context(
            task_lm=resolved_task_lm,
            task_adapter=self.task_adapter,
            runtime=self.runtime,
            control=control,
            event_handler=self.event_handler,
            gateway=resolved_gateway,
            model_id=resolved_model_id,
            inference=resolved_inference,
            capabilities=resolved_capabilities,
        )
        try:
            if program is None:
                raise ValueError("program is required for evaluate()")
            report = self._evaluate(
                dataset,
                program=program,
                candidate_ref=candidate_ref,
                context=context,
            )
        except Exception as exc:
            wrapped = context.fail(exc)
            if wrapped is exc:
                raise
            raise wrapped from exc
        context.finish()
        return report

    def evaluate_predictions(
        self,
        dataset: EvaluationDataset,
        predictions: Iterable[PredictionInput],
        *,
        candidate_ref: tuple[str, str] | None = None,
        control: Any = None,
    ) -> EvaluationReport:
        """Replay and score pre-existing predictions without binding any LM or adapter."""
        context = _create_execution_context(
            task_lm=None,
            task_adapter=None,
            runtime=self.runtime,
            control=control,
            event_handler=self.event_handler,
        )
        try:
            if predictions is None:
                raise ValueError("predictions are required for evaluate_predictions()")
            report = self._evaluate(
                dataset,
                predictions=predictions,
                candidate_ref=candidate_ref,
                context=context,
            )
        except Exception as exc:
            wrapped = context.fail(exc)
            if wrapped is exc:
                raise
            raise wrapped from exc
        context.finish()
        return report
