"""GEPA callbacks, stopping adapter, error tracking, and DSPy module monitoring."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from dspy.utils.callback import BaseCallback

from ..results import RuntimeStatistics, SearchIterationRecord
from .budget import SearchBudget

__all__ = [
    "ExecutionErrorTracker",
    "GEPACallbackAdapter",
    "GEPAStopAdapter",
    "ModuleExecutionMonitor",
    "SearchSnapshot",
    "SearchStatistics",
    "SearchStopCondition",
]


@dataclass(frozen=True)
class SearchSnapshot:
    """Immutable snapshot passed to business stop_condition callables."""

    iteration: int
    metric_calls: int
    candidate_count: int
    elapsed_seconds: float
    usage: RuntimeStatistics


@runtime_checkable
class SearchStopCondition(Protocol):
    """Protocol for caller-supplied search stop conditions."""

    def __call__(self, snapshot: SearchSnapshot) -> bool: ...


@dataclass(frozen=True)
class SearchStatistics:
    """Summary counters collected from official GEPA callbacks and result metadata."""

    budget_limit: int
    metric_calls: int
    num_full_val_evals: int | None
    stop_reason: str
    iterations: int
    candidates: int
    skipped_iterations: int
    accepted_proposals: int
    rejected_proposals: int
    merge_attempts: int
    merge_accepted: int
    merge_rejected: int
    failed_iterations: int
    unknown_iterations: int
    budget_exhausted_iterations: int = 0


class ExecutionErrorTracker:
    """Thread-safe per-run tracker keeping the first fatal error and cancellation state."""

    def __init__(self, *, is_cancellation: Callable[[Exception], bool] | None = None) -> None:
        self._lock = threading.Lock()
        self.is_cancellation = is_cancellation
        self._first: Exception | None = None
        self._first_code: str | None = None
        self._first_source: str | None = None
        self._errors: list[tuple[str, str, Exception]] = []
        self._cancel_error: Exception | None = None

    def record(
        self,
        error: Exception,
        *,
        code: str = "EXECUTION",
        source: str = "unknown",
    ) -> None:
        with self._lock:
            self._errors.append((code, source, error))
            if self._first is None:
                self._first = error
                self._first_code = code
                self._first_source = source

    def record_cancellation(self, error: Exception) -> None:
        # The runtime's check() can also raise a recorded fatal error.
        if self.is_cancellation is not None and not self.is_cancellation(error):
            self.record(error, source="runtime_check")
            return
        with self._lock:
            if self._cancel_error is None:
                self._cancel_error = error

    @property
    def first(self) -> Exception | None:
        with self._lock:
            return self._first

    @property
    def first_code(self) -> str | None:
        with self._lock:
            return self._first_code

    @property
    def first_source(self) -> str | None:
        with self._lock:
            return self._first_source

    @property
    def has_error(self) -> bool:
        with self._lock:
            return self._first is not None

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancel_error is not None

    @property
    def cancel_error(self) -> Exception | None:
        with self._lock:
            return self._cancel_error

    @property
    def errors(self) -> tuple[tuple[str, str, Exception], ...]:
        with self._lock:
            return tuple(self._errors)

    def raise_if_failed(self) -> None:
        """Raise the first fatal error if any; fatal errors take precedence over cancellation."""
        with self._lock:
            err = self._first
            cancel = self._cancel_error
        if err is not None:
            raise err
        if cancel is not None:
            raise cancel


class ModuleExecutionMonitor(BaseCallback):
    """DSPy callback detecting uncaught exceptions escaping outermost task module calls.

    DSPy's Evaluate and bootstrap_trace_data can swallow module exceptions and substitute
    failure_score=0.0 before the metric ever runs. Monitoring depth-1 module exits captures
    those failures before they corrupt search results.
    """

    def __init__(
        self,
        error_tracker: ExecutionErrorTracker,
        check_cancelled: Callable[[], None] | None = None,
        prediction_scope: Callable[..., Any] | None = None,
        is_budget_exhausted: Callable[[BaseException], bool] | None = None,
        is_budget_interception: Callable[[BaseException], bool] | None = None,
    ) -> None:
        self._errors = error_tracker
        self._check_cancelled = check_cancelled
        self._local = threading.local()
        self._prediction_scope = prediction_scope
        self._is_budget_exhausted = is_budget_exhausted
        self._is_budget_interception = is_budget_interception
        self._candidate_id: str | None = "0"
        self._pending_validation: int | None = 0

    def scoped_example(self, row: Any) -> Any:
        """Hand the worker its row ID without adding any fields to model inputs.

        DSPy Evaluate calls program(**row.inputs()) on the worker. Identical
        inputs can belong to distinct rows, so never reverse-map by value.
        """
        if self._prediction_scope is None:
            return row
        clone = row.copy()

        def inputs() -> Any:
            values = row.inputs()
            self._local.pending = (self._candidate_id, row.get("sample_id"))
            return values

        clone.inputs = inputs
        return clone

    def on_evaluation_start(self, event: Mapping[str, Any]) -> None:
        idx = event.get("candidate_idx")
        self._candidate_id = None if idx is None else str(idx)

    def begin_validation(self, idx: int) -> None:
        if self._pending_validation is not None:
            raise RuntimeError("Unconfirmed GEPA validation candidate")
        self._pending_validation = idx
        self._candidate_id = str(idx)

    def on_valset_evaluated(self, event: Mapping[str, Any]) -> None:
        idx = event.get("candidate_idx")
        if type(idx) is not int or idx != self._pending_validation:
            # GEPA swallows callback exceptions. Fail before publication
            # even when validation prediction capture is disabled.
            self._errors.record(
                RuntimeError("GEPA validation candidate ID disagrees with worker scope"),
                code="INTEGRATION",
                source="prediction_scope",
            )
        self._pending_validation = None
        self._candidate_id = None

    def on_evaluate_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        # DSPy constructs its executor after this callback. A speculative retry
        # could otherwise leave the original worker alive into the next batch.
        if instance.num_threads and instance.num_threads > 1:
            instance.timeout = 0
            instance.max_errors = 1

    def _state(self) -> tuple[list[str], int]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = []
            self._local.stack = stack
        suspended = getattr(self._local, "reflection_depth", 0)
        return stack, suspended

    @contextmanager
    def suspend_for_reflection(self) -> Iterator[None]:
        """Suspend task-module tracking while the guarded reflection proposer calls its LM."""
        depth = getattr(self._local, "reflection_depth", 0)
        self._local.reflection_depth = depth + 1
        try:
            yield
        finally:
            self._local.reflection_depth = depth

    def on_module_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ) -> None:
        stack, suspended = self._state()
        if suspended > 0:
            return
        stack.append(call_id)
        if len(stack) == 1 and self._prediction_scope is not None:
            pending = getattr(self._local, "pending", None)
            self._local.pending = None
            if pending is not None:
                scopes = self._local.scopes = ExitStack()
                try:
                    scopes.enter_context(self._prediction_scope(*pending))
                except Exception as exc:  # noqa: BLE001
                    # DSPy swallows callback exceptions.
                    self._errors.record(exc, source="prediction_scope")

    def on_module_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: Exception | None = None,
    ) -> None:
        stack, suspended = self._state()
        if suspended > 0 or not stack:
            return
        is_outermost = len(stack) == 1 and stack[-1] == call_id
        if stack[-1] == call_id:
            stack.pop()
        elif call_id in stack:
            idx = len(stack) - 1 - stack[::-1].index(call_id)
            is_outermost = idx == 0
            del stack[idx]

        if is_outermost and (scopes := getattr(self._local, "scopes", None)) is not None:
            self._local.scopes = None
            try:
                scopes.close()
            except Exception as exc:  # noqa: BLE001
                self._errors.record(exc, source="prediction_scope")
        if not is_outermost or not isinstance(exception, Exception):
            return

        if self._errors.has_error or self._errors.is_cancelled:
            return

        if self._is_cancellation_exception(exception):
            self._errors.record_cancellation(exception)
            return

        if (
            (self._is_budget_exhausted is not None and self._is_budget_exhausted(exception))
            or (
                self._is_budget_interception is not None
                and self._is_budget_interception(exception)
            )
        ):
            return

        self._errors.record(exception, code="PROGRAM", source="module")

    def _is_cancellation_exception(self, exc: Exception) -> bool:
        if self._errors.is_cancellation is not None:
            # The gateway's cancellation may be wrapped by DSPy.
            return self._errors.is_cancellation(exc)
        if self._check_cancelled is None:
            return False
        try:
            self._check_cancelled()
        except Exception as cancel_exc:  # noqa: BLE001
            return type(exc) is type(cancel_exc) or exc is cancel_exc
        return False


@dataclass
class _IterationBuffer:
    iteration: int
    branch: str = "UNKNOWN"
    parent_ids: list[str] = field(default_factory=list)
    minibatches: list[tuple[str, ...]] = field(default_factory=list)
    has_parent_eval: bool = False
    parent_has_trajectories: bool = False
    parent_scores: list[float] | None = None
    executed_signatures: set[int] = field(default_factory=set)
    reflective_dataset_built: bool = False
    reflective_components: list[str] = field(default_factory=list)
    proposal_started: bool = False
    proposal_ended: bool = False
    skipped_reason: str | None = None
    rejected: bool = False
    old_score: float | None = None
    new_score: float | None = None
    accepted_candidate_id: str | None = None
    merge_attempted: bool = False
    merge_accepted: bool = False
    merge_rejected: bool = False
    error_seen: bool = False


class GEPACallbackAdapter:
    """Translates official GEPA callbacks into SearchIterationRecords and safe engine events."""

    def __init__(
        self,
        *,
        context: Any,
        train_sample_ids: tuple[str, ...],
        val_sample_ids: tuple[str, ...],
        error_tracker: ExecutionErrorTracker,
        predictor_signatures: Mapping[str, Any],
        budget: SearchBudget,
    ) -> None:
        self._budget = budget
        self._context = context
        self._train_sample_ids = train_sample_ids
        self._val_sample_ids = val_sample_ids
        self._errors = error_tracker
        self._predictor_signatures = dict(predictor_signatures)

        self._current: _IterationBuffer | None = None
        self.iterations: list[SearchIterationRecord] = []
        self.validated_candidates: set[str] = set()
        self.accepted_candidate_ids: set[str] = set()
        self.metric_calls: int = 0
        self.skipped_iterations: int = 0
        self.accepted_proposals: int = 0
        self.rejected_proposals: int = 0
        self.merge_attempts: int = 0
        self.merge_accepted: int = 0
        self.merge_rejected: int = 0
        self.failed_iterations: int = 0
        self.unknown_iterations: int = 0
        self.budget_exhausted_iterations: int = 0

    def _context_budget_error(self) -> Exception | None:
        err = getattr(self._context, "budget_exhausted_error", None)
        return err if isinstance(err, Exception) else None

    def _sync_gateway_budget(self) -> None:
        if self._errors.has_error or self._errors.is_cancelled:
            return
        err = self._context_budget_error()
        if err is not None:
            self._budget.trip_gateway_budget(err)

    def _has_gateway_budget_exhausted(self) -> bool:
        return self._budget.gateway_exhausted is not None or self._context_budget_error() is not None

    def _is_gateway_budget_error(self, exc: BaseException) -> bool:
        predicate = getattr(self._context, "is_budget_exhausted_error", None)
        return bool(callable(predicate) and predicate(exc))

    def _emit_safe(self, stage: str, **details: Any) -> None:
        emit = getattr(self._context, "emit", None)
        if not callable(emit):
            return
        try:
            emit(stage, **details)
        except Exception:  # noqa: BLE001
            # Progress/event listener failures must never abort search or trigger retries.
            return

    def _resolve_train_id(self, raw_id: Any) -> str:
        if isinstance(raw_id, int) and 0 <= raw_id < len(self._train_sample_ids):
            return self._train_sample_ids[raw_id]
        return str(raw_id)

    def _ensure_current(self, iteration: int) -> _IterationBuffer:
        if self._current is None or self._current.iteration != iteration:
            self._current = _IterationBuffer(iteration=iteration)
        return self._current

    # --- Optimization & Iteration Lifecycle ---

    def on_optimization_start(self, event: Mapping[str, Any]) -> None:
        self._emit_safe(
            "optimization_started",
            max_metric_calls=self._budget.limit,
            metric_calls=0,
            trainset_size=int(event.get("trainset_size", len(self._train_sample_ids))),
            valset_size=int(event.get("valset_size", len(self._val_sample_ids))),
        )

    def on_iteration_start(self, event: Mapping[str, Any]) -> None:
        iteration = int(event["iteration"])
        self._current = _IterationBuffer(iteration=iteration)

    def on_candidate_selected(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        if not buf.merge_attempted:
            buf.branch = "REFLECTION"
            parent_id = str(event["candidate_idx"])
            if parent_id not in buf.parent_ids:
                buf.parent_ids.append(parent_id)

    def on_minibatch_sampled(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        if buf.branch == "UNKNOWN":
            buf.branch = "REFLECTION"
        raw_ids: Sequence[Any] = event.get("minibatch_ids", ())
        batch = tuple(self._resolve_train_id(idx) for idx in raw_ids)
        buf.minibatches.append(batch)

    def on_evaluation_end(self, event: Mapping[str, Any]) -> None:
        iteration = int(event.get("iteration", 0))
        if iteration <= 0:
            return
        buf = self._ensure_current(iteration)
        if event.get("candidate_idx") is None and len(event.get("parent_ids", ())) == 2:
            # A completed probe counts even when its full validation is denied
            # before GEPA would emit on_merge_attempted.
            self.on_merge_attempted(event)
        # Parent minibatch evaluations have candidate_idx != None and capture_traces=True.
        if event.get("candidate_idx") is not None and not buf.merge_attempted:
            buf.has_parent_eval = True
            buf.parent_has_trajectories = bool(event.get("has_trajectories"))
            scores = event.get("scores")
            buf.parent_scores = [float(s) for s in scores] if scores is not None else None
            trajectories = event.get("trajectories") or []
            for item in trajectories:
                if not isinstance(item, Mapping):
                    continue
                trace = item.get("trace") or ()
                for step in trace:
                    if not step:
                        continue
                    predictor = step[0]
                    sig = getattr(predictor, "signature", None)
                    if sig is None:
                        continue
                    for pname, expected_sig in self._predictor_signatures.items():
                        try:
                            matched = bool(sig.equals(expected_sig))
                        except Exception:  # noqa: BLE001
                            matched = False
                        if matched:
                            buf.executed_signatures.add(hash(pname))

    def on_evaluation_skipped(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        if buf.branch == "UNKNOWN":
            buf.branch = "REFLECTION"
        buf.skipped_reason = str(event.get("reason") or "unknown")

    def on_reflective_dataset_built(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        buf.reflective_dataset_built = True
        buf.reflective_components = [str(c) for c in event.get("components", ())]

    def on_proposal_start(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        buf.proposal_started = True
        if not buf.reflective_components:
            buf.reflective_components = [str(c) for c in event.get("components", ())]

    def on_proposal_end(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        buf.proposal_ended = True

    def on_valset_evaluated(self, event: Mapping[str, Any]) -> None:
        # Never publish or register a fake validation when a fatal error, cancel, or budget stop occurred.
        if self._errors.has_error or self._errors.is_cancelled or self._has_gateway_budget_exhausted():
            return
        candidate_id = str(event["candidate_idx"])
        evaluated = int(event.get("num_examples_evaluated", 0))
        total = int(event.get("total_valset_size", len(self._val_sample_ids)))
        if evaluated != len(self._val_sample_ids) or total != len(self._val_sample_ids):
            return
        if candidate_id in self.validated_candidates:
            return
        self.validated_candidates.add(candidate_id)
        # Upstream installs its budget hook only after reporting the seed.
        if candidate_id == "0" and not self._budget.offset:
            self.on_budget_updated({
                "iteration": 0, "metric_calls_used": total, "metric_calls_delta": total,
            })
        parent_ids = tuple(str(p) for p in event.get("parent_ids", ()) if p is not None)
        self._emit_safe(
            "candidate_validated",
            iteration=int(event.get("iteration", 0)),
            candidate_id=candidate_id,
            parent_ids=parent_ids,
            validation_score=float(event["average_score"]),
            evaluated=evaluated,
            total=total,
        )

    def on_candidate_accepted(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        candidate_id = str(event["new_candidate_idx"])
        buf.accepted_candidate_id = candidate_id
        buf.new_score = float(event["new_score"])
        if not buf.parent_ids:
            buf.parent_ids = [str(p) for p in event.get("parent_ids", ()) if p is not None]
        if buf.branch == "UNKNOWN":
            buf.branch = "MERGE" if buf.merge_attempted else "REFLECTION"

    def on_candidate_rejected(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        buf.rejected = True
        buf.old_score = float(event["old_score"])
        buf.new_score = float(event["new_score"])
        if buf.branch == "UNKNOWN":
            buf.branch = "REFLECTION"

    def on_merge_attempted(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        if buf.merge_attempted:
            return
        buf.branch = "MERGE"
        buf.merge_attempted = True
        buf.parent_ids = [str(p) for p in event.get("parent_ids", ()) if p is not None]
        self.merge_attempts += 1

    def on_merge_accepted(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        buf.branch = "MERGE"
        buf.merge_accepted = True
        buf.accepted_candidate_id = str(event["new_candidate_idx"])
        buf.parent_ids = [str(p) for p in event.get("parent_ids", ()) if p is not None]

    def on_merge_rejected(self, event: Mapping[str, Any]) -> None:
        buf = self._ensure_current(int(event["iteration"]))
        buf.branch = "MERGE"
        buf.merge_rejected = True
        buf.parent_ids = [str(p) for p in event.get("parent_ids", ()) if p is not None]

    def on_budget_updated(self, event: Mapping[str, Any]) -> None:
        try:
            used = self._budget.reconcile(int(event["metric_calls_used"]))
        except RuntimeError as exc:
            self._errors.record(exc, code="INTEGRATION", source="budget")
            return
        self._report_completed(used, int(event.get("iteration", 0)))

    def settle_interruption(self) -> None:
        """Flush work not reported by GEPA's whole-batch hook on abort."""
        iteration = self._current.iteration if self._current else 0
        self._report_completed(self._budget.interrupt(), iteration)

    def _report_completed(self, used: int, iteration: int) -> None:
        delta = used - self.metric_calls
        if not delta:
            return
        self.metric_calls = used
        self._emit_safe(
            "budget_updated",
            iteration=iteration,
            metric_calls=used,
            delta=delta,
        )

    def on_error(self, event: Mapping[str, Any]) -> None:
        # Don't replace a worker's cancellation with DSPy's generic batch error.
        if self._errors.is_cancelled:
            return
        exc = event.get("exception")
        if (
            not self._errors.has_error
            and isinstance(exc, Exception)
            and self._is_gateway_budget_error(exc)
        ):
            self._budget.trip_gateway_budget(self._context_budget_error() or exc)
            return
        iteration = int(event.get("iteration", 0))
        if iteration > 0 and self._current is not None and self._current.iteration == iteration:
            self._current.error_seen = True
        if isinstance(exc, Exception):
            self._errors.record(exc, code="INTEGRATION", source="gepa_on_error")

    def on_iteration_end(self, event: Mapping[str, Any]) -> None:
        iteration = int(event["iteration"])
        self._sync_gateway_budget()
        if (
            self._errors.has_error
            or self._errors.is_cancelled
            or self._budget.gateway_exhausted is not None
        ):
            self.settle_interruption()
        buf = self._current if self._current is not None and self._current.iteration == iteration else _IterationBuffer(iteration=iteration)
        self._current = None

        outcome = self._classify_iteration(buf, bool(event.get("proposal_accepted", False)))
        candidate_id = buf.accepted_candidate_id if outcome == "ACCEPTED" else None
        if candidate_id is not None and candidate_id in self.accepted_candidate_ids:
            candidate_id = None
        elif candidate_id is not None:
            self.accepted_candidate_ids.add(candidate_id)

        record = SearchIterationRecord(
            iteration=buf.iteration,
            branch=buf.branch,
            parent_ids=tuple(buf.parent_ids),
            minibatches=tuple(buf.minibatches),
            outcome=outcome,
            candidate_id=candidate_id,
        )
        self.iterations.append(record)

        self._emit_safe(
            "iteration_finished",
            iteration=record.iteration,
            branch=record.branch,
            outcome=record.outcome,
            parent_ids=record.parent_ids,
            candidate_id=record.candidate_id,
            minibatch_sizes=tuple(len(b) for b in record.minibatches),
            metric_calls=self.metric_calls,
            old_score=buf.old_score,
            new_score=buf.new_score,
        )

    def _classify_iteration(self, buf: _IterationBuffer, proposal_accepted: bool) -> str:
        # 1. Explicit error or cancellation takes priority.
        if buf.error_seen or self._errors.has_error or self._errors.is_cancelled:
            self.failed_iterations += 1
            return "INTERRUPTED" if self._errors.is_cancelled and not self._errors.has_error else "FAILED"

        if self._budget.gateway_exhausted is not None:
            self.budget_exhausted_iterations += 1
            return "BUDGET_EXHAUSTED"

        if self._budget.blocked:
            buf.branch = self._budget.blocked
            self.budget_exhausted_iterations += 1
            return "BUDGET_EXHAUSTED"

        # 2. Merge outcomes (note: merge acceptance also emits on_candidate_accepted; count once).
        if buf.merge_attempted:
            if buf.merge_accepted or (proposal_accepted and buf.accepted_candidate_id is not None):
                self.merge_accepted += 1
                return "ACCEPTED"
            if buf.merge_rejected:
                self.merge_rejected += 1
                return "REJECTED"
            self.unknown_iterations += 1
            return "UNKNOWN"

        # 3. Normal reflection outcomes.
        if buf.skipped_reason is not None:
            self.skipped_iterations += 1
            return "SKIPPED"

        if buf.accepted_candidate_id is not None and proposal_accepted:
            self.accepted_proposals += 1
            return "ACCEPTED"

        if buf.rejected:
            self.rejected_proposals += 1
            return "REJECTED"

        # 4. Detect silent upstream failures swallowed inside GEPA's reflective mutation loop.
        if buf.proposal_started and not buf.proposal_ended:
            self._errors.record(
                RuntimeError(
                    f"Iteration {buf.iteration}: reflection proposal started without producing a result"
                ),
                code="INTEGRATION",
                source="proposal_incomplete",
            )
            self.failed_iterations += 1
            return "FAILED"

        if (
            buf.has_parent_eval
            and buf.parent_has_trajectories
            and not buf.reflective_dataset_built
            and buf.parent_scores is not None
            and not all(s >= 1.0 for s in buf.parent_scores)
        ):
            # If every predictor executed in traces, reflective dataset building should not have
            # failed silently. If some conditional branch never ran, treat as a normal skip.
            all_predictors_executed = (
                len(self._predictor_signatures) > 0
                and len(buf.executed_signatures) >= len(self._predictor_signatures)
            )
            if all_predictors_executed:
                self._errors.record(
                    RuntimeError(
                        f"Iteration {buf.iteration}: reflective dataset failed to build despite executed traces"
                    ),
                    code="INTEGRATION",
                    source="reflective_dataset_missing",
                )
                self.failed_iterations += 1
                return "FAILED"
            self.skipped_iterations += 1
            return "SKIPPED"

        self.unknown_iterations += 1
        return "UNKNOWN"


class GEPAStopAdapter:
    """Official GEPA stop callback checking errors, cancellation, stop_requested, and stop_condition."""

    def __init__(
        self,
        *,
        context: Any,
        error_tracker: ExecutionErrorTracker,
        stop_condition: SearchStopCondition | None = None,
        start_monotonic: float | None = None,
        budget: SearchBudget,
    ) -> None:
        self._budget = budget
        self._context = context
        self._errors = error_tracker
        self._stop_condition = stop_condition
        self._start_monotonic = (
            start_monotonic if start_monotonic is not None else time.monotonic()
        )
        self.stop_reason: str | None = None
        self.checks: int = 0

    def __call__(self, state: Any) -> bool:
        self.checks += 1

        # 1. Fatal error stops immediately without consulting business stop_condition.
        if self._errors.has_error:
            return True

        # 2. Cancellation stops immediately without consulting business stop_condition.
        if self._errors.is_cancelled:
            return True
        check_fn = getattr(self._context, "check", None)
        if callable(check_fn):
            try:
                check_fn()
            except Exception as exc:  # noqa: BLE001
                self._errors.record_cancellation(exc)
                return True

        # 3. Host gateway budget exhaustion stops immediately without consulting stop_condition.
        gw_err = getattr(self._context, "budget_exhausted_error", None)
        if isinstance(gw_err, Exception):
            self._budget.trip_gateway_budget(gw_err)
        if self._budget.gateway_exhausted is not None:
            self._budget.reconcile(state.total_num_evals)
            self.stop_reason = "GATEWAY_BUDGET"
            return True

        used = self._budget.reconcile(state.total_num_evals)
        # 4. A denied batch has already latched the stop reason. Still deliver
        # the final snapshot, and propagate any error from the policy.
        control = getattr(self._context, "control", None)
        if self._budget.blocked:
            self.stop_reason = "BUDGET"
        elif bool(getattr(control, "stop_requested", False)):
            if self.stop_reason is None:
                self.stop_reason = "REQUESTED"
            return True

        # 4. Caller-supplied stop condition evaluated on an immutable snapshot.
        if self._stop_condition is not None:
            usage_fn = getattr(self._context, "statistics", None)
            usage = usage_fn() if callable(usage_fn) else RuntimeStatistics()
            raw_iter = getattr(state, "i", -1)
            iteration = max(0, int(raw_iter) + 1)
            snapshot = SearchSnapshot(
                iteration=iteration,
                metric_calls=used,
                candidate_count=len(getattr(state, "program_candidates", ())),
                elapsed_seconds=max(0.0, time.monotonic() - self._start_monotonic),
                usage=usage,
            )
            try:
                decision = self._stop_condition(snapshot)
            except Exception as exc:  # noqa: BLE001
                self._errors.record(exc, code="POLICY", source="stop_condition")
                return True
            if type(decision) is not bool:
                self._errors.record(
                    TypeError(
                        f"stop_condition must return bool, got {type(decision).__name__}"
                    ),
                    code="POLICY",
                    source="stop_condition",
                )
                return True
            if decision:
                if self.stop_reason is None:
                    self.stop_reason = "CONDITION"
                return True

        if self._budget.blocked or used == self._budget.limit:
            self.stop_reason = "BUDGET"
            return True

        return False
