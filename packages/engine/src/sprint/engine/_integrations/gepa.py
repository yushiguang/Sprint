"""Official dspy.GEPA search integration for ClassificationTask."""

from __future__ import annotations

import copy
import logging
import math
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, cast

import dspy
import gepa.api
from dspy.teleprompt.gepa.gepa import DspyGEPAResult
from dspy.teleprompt.gepa.gepa_flex_utils import enumerate_flex_submodules
from dspy.teleprompt.gepa.gepa_utils import DspyAdapter, LoggerAdapter
from gepa.core.adapter import EvaluationBatch

from .._contracts import ClassificationTarget, ClassificationTask, GEPAConfig
from ..feedback import ClassificationFeedback, FeedbackContext, FeedbackProvider
from ..program import ClassificationJSONAdapter
from ..results import PredictionRecord, RuntimeStatistics, SearchCandidate, SearchResult
from .callbacks import (
    ExecutionErrorTracker,
    GEPACallbackAdapter,
    GEPAStopAdapter,
    ModuleExecutionMonitor,
    SearchStatistics,
    SearchStopCondition,
)
from .capture import ValidationCapture
from .reflection import (
    ClassificationInstructionProposer,
    ReflectionConfig,
    build_component_specs,
    normalize_reflection_config,
)

__all__ = [
    "GEPAMetricAdapter",
    "GEPARunner",
    "extract_gepa_result",
    "guard_metric",
    "search",
    "validate_gepa_task",
]

logger = logging.getLogger(__name__)

_VALID_SELECTION_STRATEGIES = frozenset({"pareto", "current_best"})
_VALID_FRONTIER_TYPES = frozenset({"instance", "objective", "hybrid"})
_VALID_COMPONENT_SELECTORS = frozenset({"round_robin", "all"})


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _extract_sample_ids(
    examples: Sequence[dspy.Example],
    *,
    split: str,
    require_unique: bool = True,
) -> tuple[str, ...]:
    has_ids = [hasattr(ex, "sample_id") and ex.sample_id is not None for ex in examples]
    if any(has_ids) and not all(has_ids):
        raise ValueError(f"{split} examples must either all define sample_id or none")
    if all(has_ids):
        ids: list[str] = []
        for idx, ex in enumerate(examples):
            sid = ex.sample_id
            if not isinstance(sid, str) or not sid.strip():
                raise ValueError(f"{split}[{idx}].sample_id must be a nonblank string")
            ids.append(sid)
    else:
        ids = [f"{split}-{idx}" for idx in range(len(examples))]

    if require_unique and len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate sample_id values in {split} partition")
    return tuple(ids)


def _get_gold_value(example: dspy.Example, gold_field: str) -> Any:
    getter = getattr(example, "get", None)
    if callable(getter):
        return getter(gold_field)
    return getattr(example, gold_field, None)


def _check_recall_validation_support(
    objectives: Sequence[Any],
    targets: Sequence[ClassificationTarget],
    validation: Sequence[dspy.Example],
) -> None:
    target_by_name = {t.name: t for t in targets}
    for obj in objectives:
        obj_type_name = type(obj).__name__.lower()
        obj_kind = str(getattr(obj, "kind", "")).lower()
        if not (obj_type_name.startswith("recall") or obj_kind == "recall"):
            continue

        label = getattr(obj, "label", None)
        if label is None:
            continue

        target_name = getattr(obj, "target", None) or getattr(obj, "target_name", None)
        target: ClassificationTarget | None = None
        if isinstance(target_name, ClassificationTarget):
            target = target_name
        elif isinstance(target_name, str):
            target = target_by_name.get(target_name)
        elif len(targets) == 1:
            target = targets[0]

        if target is None:
            continue

        support = sum(1 for ex in validation if _get_gold_value(ex, target.gold_field) == label)
        if support == 0:
            obj_name = getattr(obj, "name", type(obj).__name__)
            raise ValueError(
                f"Recall objective {obj_name!r} requires at least one validation example "
                f"with {target.gold_field}={label!r}, found 0"
            )


_ALLOWED_MODULE_CALLS = (dspy.Module.__call__, dspy.Predict.__call__)


def _checked_program(program: dspy.Module) -> list[tuple[str, Any]]:
    if not isinstance(program, dspy.Module):
        raise TypeError(f"task.program must be a dspy.Module, got {type(program).__name__}")

    if type(program).__call__ not in _ALLOWED_MODULE_CALLS:
        raise ValueError(
            f"Custom __call__ override on {type(program).__name__} is not supported; "
            "implement forward() so DSPy callbacks and failure guards remain active"
        )
    for sub_name, sub_module in program.named_sub_modules():
        if isinstance(sub_module, dspy.Module) and type(sub_module).__call__ not in _ALLOWED_MODULE_CALLS:
            raise ValueError(
                f"Custom __call__ override on submodule {sub_name!r} "
                f"({type(sub_module).__name__}) is not supported; implement forward() instead"
            )

    flex_submodules = enumerate_flex_submodules(program)
    if flex_submodules:
        raise ValueError(
            "dspy.Flex code optimization is not supported in this version; "
            f"found Flex submodules: {sorted(flex_submodules)}"
        )

    predictors = list(program.named_predictors())
    if not predictors:
        raise ValueError("task.program must expose at least one predictor via named_predictors()")

    names: list[str] = []
    for name, predictor in predictors:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Predictor name must be a nonblank string, got {name!r}")
        if getattr(predictor, "lm", None) is not None:
            raise ValueError(
                f"Predictor {name!r} has an explicit lm bound; "
                "bind models exclusively through context.task_lm"
            )
        names.append(name)

    if len(set(names)) != len(names):
        raise ValueError("task.program predictor names must be unique")

    # Verify deepcopy preserves predictor names and structure before spending any budget.
    try:
        cloned = copy.deepcopy(program)
    except Exception as exc:
        raise ValueError(f"task.program must support deepcopy: {exc}") from exc

    cloned_names = [name for name, _ in cloned.named_predictors()]
    if cloned_names != names:
        raise ValueError(
            f"deepcopy(task.program) changed predictor names: {names!r} -> {cloned_names!r}"
        )

    return predictors


def validate_gepa_task(
    task: ClassificationTask,
    context: Any,
    stop_condition: SearchStopCondition | None = None,
    *,
    precomputed_seed_validation: Sequence[PredictionRecord] | None = None,
) -> tuple[
    GEPAConfig,
    ReflectionConfig,
    list[tuple[str, Any]],
    tuple[str, ...],
    tuple[str, ...],
    dspy.Adapter,
]:
    """Validate task, GEPA configuration, program, and runtime context prior to any LM call."""
    if not isinstance(task.optimizer, GEPAConfig):
        raise TypeError(
            f"task.optimizer must be a GEPAConfig, got {type(task.optimizer).__name__}"
        )
    config = task.optimizer

    if not task.targets:
        raise ValueError("task.targets must be nonempty")

    train = list(task.dataset.train)
    validation = list(task.dataset.validation)
    if not train:
        raise ValueError("task.dataset.train must be nonempty")
    if not validation:
        raise ValueError("task.dataset.validation must be nonempty")

    train_sample_ids = _extract_sample_ids(train, split="train", require_unique=True)
    val_sample_ids = _extract_sample_ids(validation, split="validation", require_unique=True)

    # Budget and minibatch validation.
    if not _is_strict_int(config.max_metric_calls) or config.max_metric_calls <= 0:
        raise ValueError("optimizer.max_metric_calls must be a positive integer")
    if precomputed_seed_validation is None and config.max_metric_calls <= len(validation):
        raise ValueError(
            f"optimizer.max_metric_calls ({config.max_metric_calls}) must be greater than "
            f"validation set size ({len(validation)}) to run at least one search iteration"
        )

    if (
        not _is_strict_int(config.reflection_minibatch_size)
        or config.reflection_minibatch_size < 1
    ):
        raise ValueError("optimizer.reflection_minibatch_size must be a positive integer")
    if config.reflection_minibatch_size > len(train):
        raise ValueError(
            f"optimizer.reflection_minibatch_size ({config.reflection_minibatch_size}) "
            f"must not exceed train set size ({len(train)})"
        )

    # Strategy, frontier, component selector, merge, and seed validation.
    if config.candidate_selection_strategy not in _VALID_SELECTION_STRATEGIES:
        raise ValueError(
            f"optimizer.candidate_selection_strategy must be one of "
            f"{sorted(_VALID_SELECTION_STRATEGIES)}, got {config.candidate_selection_strategy!r}"
        )
    if config.frontier_type not in _VALID_FRONTIER_TYPES:
        raise ValueError(
            f"optimizer.frontier_type must be one of {sorted(_VALID_FRONTIER_TYPES)}, "
            f"got {config.frontier_type!r}"
        )
    if config.component_selector not in _VALID_COMPONENT_SELECTORS:
        raise ValueError(
            f"optimizer.component_selector must be one of {sorted(_VALID_COMPONENT_SELECTORS)}, "
            f"got {config.component_selector!r}"
        )
    if not isinstance(config.use_merge, bool):
        raise TypeError("optimizer.use_merge must be a bool")
    if not _is_strict_int(config.max_merge_invocations):
        raise TypeError("optimizer.max_merge_invocations must be an integer")
    if config.use_merge and config.max_merge_invocations <= 0:
        raise ValueError("optimizer.max_merge_invocations must be positive when use_merge=True")
    if not config.use_merge and config.max_merge_invocations < 0:
        raise ValueError("optimizer.max_merge_invocations must be non-negative")
    if not _is_strict_int(config.seed):
        raise TypeError("optimizer.seed must be an integer")

    reflection_config = normalize_reflection_config(config.reflection)

    if stop_condition is not None and not callable(stop_condition):
        raise TypeError("stop_condition must be callable or None")

    # Program validation.
    predictors = _checked_program(task.program)
    if config.use_merge and len(predictors) < 2:
        raise ValueError(
            "optimizer.use_merge=True requires at least two optimizable predictors"
        )

    # Objectives & frontier compatibility.
    objectives = tuple(task.evaluation.objectives or ())
    if config.frontier_type in ("objective", "hybrid") and not objectives:
        raise ValueError(
            f"optimizer.frontier_type={config.frontier_type!r} requires at least one objective "
            "in task.evaluation.objectives"
        )
    _check_recall_validation_support(objectives, task.targets, validation)

    if task.evaluation.feedback is not None and not callable(task.evaluation.feedback):
        raise TypeError("task.evaluation.feedback must be callable or None")

    # Context & runtime validation.
    if getattr(context, "task_lm", None) is None:
        raise ValueError("context.task_lm must be provided for GEPA search")
    if getattr(context, "reflection_lm", None) is None:
        raise ValueError("context.reflection_lm must be provided for GEPA search")

    runtime = getattr(context, "runtime", None)
    if runtime is None:
        raise ValueError("context.runtime must be provided")
    num_threads = getattr(runtime, "num_threads", None)
    if type(num_threads) is not int or num_threads < 1:
        raise ValueError("context.runtime.num_threads must be a positive integer")

    raw_adapter = getattr(context, "task_adapter", None)
    task_adapter = (
        raw_adapter
        if raw_adapter is not None
        else ClassificationJSONAdapter.for_program(task.program, task.targets)
    )
    if not isinstance(task_adapter, dspy.Adapter):
        raise TypeError(
            f"context.task_adapter must be a dspy.Adapter or None, got {type(task_adapter).__name__}"
        )

    return config, reflection_config, predictors, train_sample_ids, val_sample_ids, task_adapter


class GEPAMetricAdapter:
    """Bridges SampleEvaluator and FeedbackProvider to DSPy GEPA's 5-argument metric contract."""

    def __init__(
        self,
        evaluator: Any,
        *,
        targets: tuple[ClassificationTarget, ...],
        feedback: FeedbackProvider | None = None,
        contrast_library: Any = None,
        has_objectives: bool = False,
        capture: ValidationCapture | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.targets = tuple(targets)
        self.feedback: FeedbackProvider = (
            feedback if feedback is not None else ClassificationFeedback()
        )
        self.contrast_library = contrast_library
        self.has_objectives = has_objectives
        self.capture = capture

    def __call__(
        self,
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: list[Any] | None = None,
        pred_name: str | None = None,
        pred_trace: list[Any] | None = None,
    ) -> dspy.Prediction:
        record: PredictionRecord = self.evaluator.evaluate(gold, pred)
        score = float(record.score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Sample score must be a finite float in [0, 1], got {score!r}")

        if pred_name is not None:
            fb_context = FeedbackContext(
                example=gold,
                prediction=pred,
                targets=self.targets,
                record=record,
                predictor_name=pred_name,
                trace=trace,
                predictor_trace=pred_trace,
                contrast_library=self.contrast_library,
            )
            fb_text = self.feedback(fb_context)
            if fb_text is not None and not isinstance(fb_text, str):
                raise TypeError(
                    f"Feedback provider must return str or None, got {type(fb_text).__name__}"
                )
            return dspy.Prediction(score=score, feedback=fb_text)

        raw_objectives = self.evaluator.objectives(record) if self.has_objectives else {}
        validated_objectives: dict[str, float] = {}
        if raw_objectives:
            for name, val in raw_objectives.items():
                if val is None:
                    continue
                fval = float(val)
                if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
                    raise ValueError(
                        f"Objective {name!r} contribution must be finite in [0, 1], got {val!r}"
                    )
                validated_objectives[str(name)] = fval

        metric = dspy.Prediction(
            score=score,
            objective_scores=validated_objectives,
            feedback=None,
        )
        if self.capture is not None:
            self.capture.remember(gold, pred, metric, record)
        return metric


def guard_metric(
    metric: Callable[..., Any],
    error_tracker: ExecutionErrorTracker,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> Callable[..., Any]:
    """Wrap metric so unexpected policy/scoring exceptions are recorded before DSPy can swallow them."""

    def check_batch() -> None:
        if error_tracker.has_error or error_tracker.is_cancelled:
            # Never re-raise a shared exception on a late worker: that would
            # mutate the traceback already being returned to the caller.
            raise RuntimeError("search batch already interrupted")
        if check_cancelled is not None:
            try:
                check_cancelled()
            except Exception as exc:
                error_tracker.record_cancellation(exc)
                raise

    def guarded(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: list[Any] | None = None,
        pred_name: str | None = None,
        pred_trace: list[Any] | None = None,
    ) -> Any:
        check_batch()
        try:
            result = metric(gold, pred, trace, pred_name, pred_trace)
        except Exception as exc:
            if check_cancelled is not None:
                try:
                    check_cancelled()
                except Exception as cancel_exc:
                    if type(exc) is type(cancel_exc) or exc is cancel_exc:
                        error_tracker.record_cancellation(exc)
                        raise
            error_tracker.record(exc, code="POLICY", source="metric")
            raise
        # User scoring/feedback can itself request cancellation.
        check_batch()
        return result

    return guarded


def _resolve_evaluator(task: ClassificationTask, context: Any) -> Any:
    injected = getattr(context, "sample_evaluator", None)
    if injected is not None:
        return injected
    from .._evaluation import SampleEvaluator

    return SampleEvaluator(task.targets, task.evaluation)


def _prediction_from_record(
    record: PredictionRecord,
    targets: tuple[ClassificationTarget, ...],
) -> dspy.Prediction:
    fields: dict[str, Any] = {
        target.prediction_field: record.predicted.get(target.name) for target in targets
    }
    fields["output_status"] = record.status.value
    if record.rationale is not None:
        fields["rationale"] = record.rationale
    return dspy.Prediction(**fields)


def _prepare_precomputed_seed_batch(
    precomputed_seed_validation: Sequence[PredictionRecord],
    *,
    frozen_val: Sequence[dspy.Example],
    val_sample_ids: tuple[str, ...],
    targets: tuple[ClassificationTarget, ...],
    evaluator: Any,
    has_objectives: bool,
) -> tuple[tuple[PredictionRecord, ...], EvaluationBatch[Any, Any]]:
    if isinstance(precomputed_seed_validation, (str, bytes)):
        raise TypeError("precomputed_seed_validation must be a sequence of PredictionRecord")

    by_id: dict[str, PredictionRecord] = {}
    for record in precomputed_seed_validation:
        if not isinstance(record, PredictionRecord):
            raise TypeError(
                "precomputed_seed_validation must contain PredictionRecord instances, "
                f"got {type(record).__name__}"
            )
        if record.sample_id in by_id:
            raise ValueError(
                f"Duplicate sample_id values in precomputed_seed_validation: {record.sample_id!r}"
            )
        by_id[record.sample_id] = record

    expected_ids = set(val_sample_ids)
    actual_ids = set(by_id.keys())
    if actual_ids != expected_ids:
        missing = len(expected_ids - actual_ids)
        extra = len(actual_ids - expected_ids)
        raise ValueError(
            "precomputed_seed_validation sample_id coverage mismatch: "
            f"missing={missing}, extra={extra}"
        )

    target_names = {t.name for t in targets}
    ordered_records: list[PredictionRecord] = []
    outputs: list[dspy.Prediction] = []
    scores: list[float] = []
    objectives_list: list[dict[str, float]] = []

    for example, sid in zip(frozen_val, val_sample_ids, strict=True):
        record = by_id[sid]
        for target in targets:
            expected_gold = _get_gold_value(example, target.gold_field)
            if target.name not in record.gold or record.gold[target.name] != expected_gold:
                raise ValueError(
                    f"precomputed_seed_validation gold mismatch for sample {sid!r}, "
                    f"target {target.name!r}"
                )
        if set(record.predicted.keys()) != target_names:
            raise ValueError(
                f"precomputed_seed_validation predicted keys mismatch for sample {sid!r}"
            )
        score = float(record.score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Sample score must be a finite float in [0, 1], got {score!r}")

        validated_objectives: dict[str, float] = {}
        if has_objectives:
            raw_objectives = evaluator.objectives(record)
            if raw_objectives:
                for name, val in raw_objectives.items():
                    if val is None:
                        continue
                    fval = float(val)
                    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
                        raise ValueError(
                            f"Objective {name!r} contribution must be finite in [0, 1], got {val!r}"
                        )
                    validated_objectives[str(name)] = fval

        ordered_records.append(replace(record, candidate_id="0", rationale=None))
        outputs.append(_prediction_from_record(record, targets))
        scores.append(score)
        objectives_list.append(validated_objectives)

    eval_batch: EvaluationBatch[Any, Any] = EvaluationBatch(
        outputs=outputs,
        scores=scores,
        trajectories=None,
        objective_scores=objectives_list if any(objectives_list) else None,
        num_metric_calls=0,
    )
    return tuple(ordered_records), eval_batch


class _SeedReusingAdapter:
    """One-shot wrapper around DspyAdapter reusing precomputed seed validation results."""

    def __init__(
        self,
        inner: Any,
        *,
        expected_batch: Sequence[dspy.Example],
        seed_candidate: Mapping[str, str],
        seed_eval_batch: EvaluationBatch[Any, Any],
    ) -> None:
        self._inner = inner
        self._expected_batch = tuple(expected_batch)
        self._seed_candidate = dict(seed_candidate)
        self._seed_eval_batch = seed_eval_batch
        self._armed = True
        self._lock = threading.Lock()
        self.reused_seed_calls = 0

    def evaluate(
        self,
        batch: Sequence[dspy.Example],
        candidate: Mapping[str, str],
        capture_traces: bool = False,
        num_threads: int | None = None,
    ) -> Any:
        with self._lock:
            armed = self._armed
            if armed and (
                capture_traces is False
                and len(batch) == len(self._expected_batch)
                and all(actual is expected for actual, expected in zip(batch, self._expected_batch))
                and dict(candidate) == self._seed_candidate
            ):
                self._armed = False
                self.reused_seed_calls += 1
                return self._seed_eval_batch
            if armed:
                # Never leave the one-shot interceptor armed past the first evaluate call.
                self._armed = False
        return self._inner.evaluate(
            batch,
            candidate,
            capture_traces=capture_traces,
            num_threads=num_threads,
        )

    def batch_evaluate(
        self,
        items: Sequence[tuple[Mapping[str, str], Sequence[dspy.Example]]],
        *,
        capture_traces: bool = True,
    ) -> Any:
        return self._inner.batch_evaluate(items, capture_traces=capture_traces)

    def make_reflective_dataset(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.make_reflective_dataset(*args, **kwargs)

    def propose_new_texts(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.propose_new_texts(*args, **kwargs)

    def build_program(self, candidate: dict[str, str]) -> Any:
        return self._inner.build_program(candidate)

    def get_adapter_state(self) -> Any:
        return self._inner.get_adapter_state()

    def set_adapter_state(self, state: Any) -> None:
        self._inner.set_adapter_state(state)

    def stripped_lm_call(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.stripped_lm_call(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def extract_gepa_result(
    details: Any,
    *,
    run_id: str,
    val_sample_ids: tuple[str, ...],
    observer: GEPACallbackAdapter,
    stopper: GEPAStopAdapter,
    config: GEPAConfig,
    runtime_statistics: RuntimeStatistics,
    metric_calls_offset: int = 0,
) -> SearchResult:
    """Validate and convert DspyGEPAResult into a public SearchResult with full candidate evidence."""
    if details is None:
        raise ValueError("dspy.GEPA.compile did not produce detailed_results (track_stats=True required)")

    raw_candidates = getattr(details, "candidates", None)
    if not raw_candidates:
        raise ValueError("GEPA produced no candidates")

    n = len(raw_candidates)
    parents = getattr(details, "parents", None)
    agg_scores = getattr(details, "val_aggregate_scores", None)
    subscores = getattr(details, "val_subscores", None)
    discovery = getattr(details, "discovery_eval_counts", None)
    agg_subscores = getattr(details, "val_aggregate_subscores", None)

    if parents is None or len(parents) != n:
        raise ValueError(f"GEPA detailed_results.parents length mismatch: expected {n}")
    if agg_scores is None or len(agg_scores) != n:
        raise ValueError(
            f"GEPA detailed_results.val_aggregate_scores length mismatch: expected {n}"
        )
    if subscores is None or len(subscores) != n:
        raise ValueError(f"GEPA detailed_results.val_subscores length mismatch: expected {n}")
    if discovery is None or len(discovery) != n:
        raise ValueError(
            f"GEPA detailed_results.discovery_eval_counts length mismatch: expected {n}"
        )
    if agg_subscores is not None and len(agg_subscores) != n:
        raise ValueError(
            f"GEPA detailed_results.val_aggregate_subscores length mismatch: expected {n}"
        )

    # Validate seed lineage at index 0.
    seed_parents = [p for p in parents[0] if p is not None]
    if seed_parents:
        raise ValueError(f"Seed candidate 0 must not have parent indices, got {parents[0]!r}")

    positions = set(range(len(val_sample_ids)))
    candidates: list[SearchCandidate] = []
    for idx, program in enumerate(raw_candidates):
        parent_list = parents[idx]
        resolved_parents: list[str] = []
        for parent_idx in parent_list:
            if parent_idx is None:
                continue
            if not _is_strict_int(parent_idx) or not (0 <= parent_idx < idx):
                raise ValueError(
                    f"Invalid parent index {parent_idx!r} for candidate {idx}"
                )
            resolved_parents.append(str(parent_idx))
        if idx > 0 and not resolved_parents:
            raise ValueError(f"Non-seed candidate {idx} must reference at least one parent")

        score_map = subscores[idx]
        if not isinstance(score_map, dict) or set(score_map.keys()) != positions:
            raise ValueError(
                f"Incomplete validation coverage for candidate {idx}: "
                f"expected positions {sorted(positions)}, got {sorted(score_map.keys()) if isinstance(score_map, dict) else score_map!r}"
            )

        val_agg = float(agg_scores[idx])
        if not math.isfinite(val_agg):
            raise ValueError(f"Non-finite validation_score for candidate {idx}: {val_agg!r}")

        sample_scores: dict[str, float] = {}
        for pos in range(len(val_sample_ids)):
            sval = float(score_map[pos])
            if not math.isfinite(sval):
                raise ValueError(
                    f"Non-finite validation sample score for candidate {idx}, sample {val_sample_ids[pos]!r}"
                )
            sample_scores[val_sample_ids[pos]] = sval

        objective_scores: dict[str, float] = {}
        if agg_subscores is not None and agg_subscores[idx] is not None:
            for obj_name, obj_val in agg_subscores[idx].items():
                fval = float(obj_val)
                if not math.isfinite(fval):
                    raise ValueError(
                        f"Non-finite objective score {obj_name!r} for candidate {idx}: {obj_val!r}"
                    )
                objective_scores[str(obj_name)] = fval

        disc_calls = discovery[idx]
        adjusted_disc_calls = (
            max(0, int(disc_calls) - metric_calls_offset) if disc_calls is not None else None
        )
        candidates.append(
            SearchCandidate(
                candidate_id=str(idx),
                program=program,
                parent_ids=tuple(resolved_parents),
                validation_score=val_agg,
                objective_scores=objective_scores,
                validation_sample_scores=sample_scores,
                discovery_metric_calls=adjusted_disc_calls,
            )
        )

    best_idx = details.best_idx
    if not _is_strict_int(best_idx) or not (0 <= best_idx < n):
        raise ValueError(f"Invalid best_idx {best_idx!r} for {n} candidates")

    total_metric_calls = (
        max(0, int(details.total_metric_calls) - metric_calls_offset)
        if details.total_metric_calls is not None
        else observer.metric_calls
    )

    if stopper.stop_reason is not None:
        stop_reason = stopper.stop_reason
    elif total_metric_calls >= config.max_metric_calls:
        stop_reason = "BUDGET"
    else:
        stop_reason = "UNKNOWN"

    raw_num_full_val_evals = details.num_full_val_evals
    if raw_num_full_val_evals is not None:
        val_eval_count = int(raw_num_full_val_evals)
        num_full_val_evals: int | None = (
            max(0, val_eval_count - 1) if metric_calls_offset > 0 else val_eval_count
        )
    else:
        num_full_val_evals = None

    statistics = SearchStatistics(
        budget_limit=config.max_metric_calls,
        metric_calls=total_metric_calls,
        num_full_val_evals=num_full_val_evals,
        stop_reason=stop_reason,
        iterations=len(observer.iterations),
        candidates=len(candidates),
        skipped_iterations=observer.skipped_iterations,
        accepted_proposals=observer.accepted_proposals,
        rejected_proposals=observer.rejected_proposals,
        merge_attempts=observer.merge_attempts,
        merge_accepted=observer.merge_accepted,
        merge_rejected=observer.merge_rejected,
        failed_iterations=observer.failed_iterations,
        unknown_iterations=observer.unknown_iterations,
    )

    result_seed = config.seed if details.seed is None else int(details.seed)
    return SearchResult(
        run_id=run_id,
        candidates=tuple(candidates),
        baseline_id="0",
        optimizer_best_id=str(best_idx),
        seed=result_seed,
        iterations=tuple(observer.iterations),
        statistics=statistics,
        runtime_statistics=runtime_statistics,
        sample_sets=None,
    )


def _check_search_exit(
    error_tracker: ExecutionErrorTracker,
    context: Any,
    *,
    cause: Exception | None = None,
) -> None:
    """Adjudicate search exit: recorded fatal errors first, then cancellation, then original cause."""
    if error_tracker.has_error:
        root = error_tracker.first
        assert root is not None
        # Preserve the gateway exception behind DSPy's LM wrapper instead
        # of replacing it with the parallel executor's generic batch error.
        if cause is None or root is cause or root.__cause__ is not None:
            raise root
        raise root from cause

    if error_tracker.is_cancelled:
        cancel_err = error_tracker.cancel_error
        assert cancel_err is not None
        if cause is None or cancel_err is cause:
            raise cancel_err
        raise cancel_err from cause

    check_fn = getattr(context, "check", None)
    if callable(check_fn):
        check_fn()


def _emit_safe(context: Any, stage: str, **details: Any) -> None:
    emit = getattr(context, "emit", None)
    if not callable(emit):
        return
    try:
        emit(stage, **details)
    except Exception:  # noqa: BLE001
        return


def search(
    task: ClassificationTask,
    context: Any,
    stop_condition: SearchStopCondition | None = None,
    *,
    precomputed_seed_validation: Sequence[PredictionRecord] | None = None,
) -> SearchResult:
    """Run official GEPA search for a ClassificationTask and return full SearchResult."""
    check_fn = getattr(context, "check", None)
    if callable(check_fn):
        check_fn()

    (
        config,
        reflection_config,
        _predictors,
        train_sample_ids,
        val_sample_ids,
        task_adapter,
    ) = validate_gepa_task(
        task,
        context,
        stop_condition,
        precomputed_seed_validation=precomputed_seed_validation,
    )

    objectives = tuple(task.evaluation.objectives or ())
    if objectives and (
        config.frontier_type == "instance"
        or config.candidate_selection_strategy == "current_best"
    ):
        _emit_safe(
            context,
            "search_advisory",
            code="OBJECTIVES_NOT_VOTING",
            frontier_type=config.frontier_type,
            candidate_selection_strategy=config.candidate_selection_strategy,
            objective_count=len(objectives),
        )

    evaluator = _resolve_evaluator(task, context)
    error_tracker = ExecutionErrorTracker()
    start_monotonic = time.monotonic()

    # Freeze snapshots of trainset, valset, and student program before compile.
    frozen_train = list(task.dataset.train)
    frozen_val = list(task.dataset.validation)

    ordered_seed_records: tuple[PredictionRecord, ...] | None = None
    seed_eval_batch: EvaluationBatch[Any, Any] | None = None
    seed_offset = 0
    if precomputed_seed_validation is not None:
        ordered_seed_records, seed_eval_batch = _prepare_precomputed_seed_batch(
            precomputed_seed_validation,
            frozen_val=frozen_val,
            val_sample_ids=val_sample_ids,
            targets=task.targets,
            evaluator=evaluator,
            has_objectives=bool(objectives),
        )
        seed_offset = len(frozen_val)

    capture = None
    if getattr(context.runtime, "capture_search_predictions", False):
        if any(ex.get("sample_id") is None for ex in frozen_val):
            raise ValueError("Validation capture requires explicit validation sample_id values")
        if {id(ex) for ex in frozen_train}.intersection(map(id, frozen_val)):
            raise ValueError("Validation capture requires distinct train and validation examples")
        capture = ValidationCapture(
            frozen_val,
            val_sample_ids,
            error_tracker,
            precomputed_seed_records=ordered_seed_records,
        )
    student = copy.deepcopy(task.program)

    predictor_signatures = {name: pred.signature for name, pred in student.named_predictors()}
    component_specs = build_component_specs(student, task.targets, reflection_config)

    monitor = ModuleExecutionMonitor(
        error_tracker,
        check_cancelled=check_fn if callable(check_fn) else None,
    )
    proposer = ClassificationInstructionProposer(
        component_specs,
        error_tracker=error_tracker,
        check_cancelled=check_fn if callable(check_fn) else None,
        module_monitor=monitor,
    )

    raw_metric = GEPAMetricAdapter(
        evaluator,
        targets=task.targets,
        feedback=task.evaluation.feedback,
        contrast_library=task.contrast_library,
        has_objectives=bool(objectives),
        capture=capture,
    )
    guarded_metric = guard_metric(
        raw_metric,
        error_tracker,
        check_cancelled=check_fn if callable(check_fn) else None,
    )

    observer = GEPACallbackAdapter(
        context=context,
        train_sample_ids=train_sample_ids,
        val_sample_ids=val_sample_ids,
        error_tracker=error_tracker,
        predictor_signatures=predictor_signatures,
        metric_calls_offset=seed_offset,
    )
    stopper = GEPAStopAdapter(
        context=context,
        error_tracker=error_tracker,
        stop_condition=stop_condition,
        start_monotonic=start_monotonic,
        metric_calls_offset=seed_offset,
    )

    gepa_callbacks = [capture, observer] if capture is not None else [observer]
    effective_max_metric_calls = config.max_metric_calls + seed_offset

    if callable(check_fn):
        check_fn()

    extra_callbacks = list(getattr(context, "dspy_callbacks", None) or ())
    dspy_callbacks = [*extra_callbacks, monitor]
    if capture is not None:
        dspy_callbacks.append(capture)

    details: Any
    seed_adapter: _SeedReusingAdapter | None = None
    with dspy.context(
        lm=context.task_lm,
        adapter=task_adapter,
        callbacks=dspy_callbacks,
        trace=[],
        disable_history=True,
    ):
        try:
            if seed_eval_batch is not None:
                rng = random.Random(config.seed)
                instruction_predictors = list(student.named_predictors())

                def _make_feedback_fn(pred_name: str, predictor: Any) -> Any:
                    def feedback_fn(
                        predictor_output: dict[str, Any],
                        predictor_inputs: dict[str, Any],
                        module_inputs: dspy.Example,
                        module_outputs: dspy.Prediction,
                        captured_trace: Any,
                    ) -> Any:
                        trace_for_pred = [(predictor, predictor_inputs, predictor_output)]
                        out = guarded_metric(
                            module_inputs,
                            module_outputs,
                            captured_trace,
                            pred_name,
                            trace_for_pred,
                        )
                        if hasattr(out, "feedback"):
                            if out["feedback"] is None:
                                out["feedback"] = f"This trajectory got a score of {out['score']}."
                            return out
                        return {
                            "score": out,
                            "feedback": f"This trajectory got a score of {out}.",
                        }

                    return feedback_fn

                feedback_map = {
                    name: _make_feedback_fn(name, pred) for name, pred in instruction_predictors
                }
                dspy_adapter = DspyAdapter(
                    student_module=student,
                    metric_fn=guarded_metric,
                    feedback_map=feedback_map,
                    failure_score=0.0,
                    num_threads=context.runtime.num_threads,
                    add_format_failure_as_feedback=False,
                    rng=rng,
                    reflection_lm=context.reflection_lm,
                    custom_instruction_proposer=proposer,
                    warn_on_score_mismatch=True,
                    reflection_minibatch_size=config.reflection_minibatch_size,
                )
                seed_candidate = {
                    name: pred.signature.instructions for name, pred in instruction_predictors
                }
                seed_adapter = _SeedReusingAdapter(
                    dspy_adapter,
                    expected_batch=frozen_val,
                    seed_candidate=seed_candidate,
                    seed_eval_batch=seed_eval_batch,
                )
                gepa_result: Any = gepa.api.optimize(
                    seed_candidate=seed_candidate,
                    trainset=frozen_train,
                    valset=frozen_val,
                    adapter=cast(Any, seed_adapter),
                    reflection_lm=(lambda x: dspy_adapter.stripped_lm_call(x)[0])
                    if context.reflection_lm is not None
                    else None,
                    candidate_selection_strategy=cast(
                        Literal["pareto", "current_best"], config.candidate_selection_strategy
                    ),
                    skip_perfect_score=True,
                    reflection_minibatch_size=config.reflection_minibatch_size,
                    module_selector=config.component_selector,
                    perfect_score=1.0,
                    use_merge=config.use_merge,
                    max_merge_invocations=config.max_merge_invocations,
                    max_metric_calls=effective_max_metric_calls,
                    logger=LoggerAdapter(logger),
                    run_dir=None,
                    use_wandb=False,
                    use_mlflow=False,
                    track_best_outputs=False,
                    display_progress_bar=False,
                    raise_on_exception=True,
                    seed=config.seed,
                    frontier_type=cast(
                        Literal["instance", "objective", "hybrid"], config.frontier_type
                    ),
                    acceptance_criterion="strict_improvement",
                    val_evaluation_policy="full_eval",
                    cache_evaluation=False,
                    callbacks=cast(Any, gepa_callbacks),
                    stop_callbacks=cast(Any, [stopper]),
                )
                details = DspyGEPAResult.from_gepa_result(gepa_result, dspy_adapter)
            else:
                optimizer = dspy.GEPA(
                    metric=guarded_metric,
                    failure_score=0.0,
                    perfect_score=1.0,
                    warn_on_score_mismatch=True,
                    track_stats=True,
                    track_best_outputs=False,
                    max_metric_calls=config.max_metric_calls,
                    reflection_lm=context.reflection_lm,
                    instruction_proposer=proposer,
                    reflection_minibatch_size=config.reflection_minibatch_size,
                    skip_perfect_score=True,
                    add_format_failure_as_feedback=False,
                    candidate_selection_strategy=config.candidate_selection_strategy,
                    component_selector=config.component_selector,
                    use_merge=config.use_merge,
                    max_merge_invocations=config.max_merge_invocations,
                    num_threads=context.runtime.num_threads,
                    seed=config.seed,
                    gepa_kwargs={
                        "frontier_type": config.frontier_type,
                        "acceptance_criterion": "strict_improvement",
                        "val_evaluation_policy": "full_eval",
                        "cache_evaluation": False,
                        "callbacks": gepa_callbacks,
                        "stop_callbacks": [stopper],
                    },
                )
                optimized = optimizer.compile(
                    student=student,
                    trainset=frozen_train,
                    valset=frozen_val,
                )
                details = getattr(optimized, "detailed_results", None)
        except Exception as exc:
            _check_search_exit(error_tracker, context, cause=exc)
            raise

    _check_search_exit(error_tracker, context)
    if seed_adapter is not None and seed_adapter.reused_seed_calls != 1:
        raise ValueError(
            "Precomputed seed validation was not consumed exactly once by GEPA: "
            f"reused_seed_calls={seed_adapter.reused_seed_calls}"
        )

    usage_fn = getattr(context, "statistics", None)
    runtime_stats = usage_fn() if callable(usage_fn) else RuntimeStatistics()

    result = extract_gepa_result(
        details,
        run_id=str(context.run_id),
        val_sample_ids=val_sample_ids,
        observer=observer,
        stopper=stopper,
        config=config,
        runtime_statistics=runtime_stats,
        metric_calls_offset=seed_offset,
    )
    if capture is not None:
        result = replace(
            result,
            validation_records=capture.finish(result.candidates),
            validation_dataset_version=task.dataset.version,
        )

    _check_search_exit(error_tracker, context)
    _emit_safe(
        context,
        "search_stopped",
        reason=result.statistics.stop_reason,
        metric_calls=result.statistics.metric_calls,
        candidate_count=len(result.candidates),
    )
    return result


class GEPARunner:
    """Object-oriented runner facade around _integrations.gepa.search."""

    def run(
        self,
        task: ClassificationTask,
        context: Any,
        stop_condition: SearchStopCondition | None = None,
        *,
        precomputed_seed_validation: Sequence[PredictionRecord] | None = None,
    ) -> SearchResult:
        return search(
            task,
            context,
            stop_condition=stop_condition,
            precomputed_seed_validation=precomputed_seed_validation,
        )
