"""Per-run execution control, lifecycle state machine, ModelGateway binding, and errors."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any
from weakref import WeakValueDictionary

import dspy
from dspy.clients.base_lm import BaseLM
from dspy.lm15 import LM15Error, Request, Response
from dspy.utils.exceptions import LMError

from ._contracts import InferenceSpec, RuntimeConfig
from .events import (
    EVENT_SCHEMA_VERSION,
    CandidateValidated,
    EvaluationFinished,
    EvaluationProgress,
    EventHandler,
    EventPayload,
    ExecutionMode,
    IterationFinished,
    OptimizationEvent,
    OptimizationProgress,
    PartialResult,
    SearchProgress,
    SearchStopped,
    StageEvent,
    StateChanged,
    freeze_event_value,
)
from .gateway import (
    AttemptLedger,
    AttemptRecord,
    ExecutionPhase,
    ModelBudgetExhaustedError,
    ModelCapabilities,
    ModelGateway,
    ModelGatewayError,
    ModelRequestCancelled,
    ModelRole,
    _from_dspy_usage,
    _HostGatewayEngine,
    _model_call_scope,
    create_template_lm,
    is_bindable_engine,
)
from .results import RuntimeStatistics, SearchResult

__all__ = [
    "ExecutionCancelled",
    "ExecutionContext",
    "ExecutionControl",
    "ExecutionFailed",
    "ExecutionInterrupted",
    "ExecutionScope",
    "PartialResult",
    "ValidationExecutionFailed",
]

_VALID_MODES = frozenset({"search", "run", "evaluate"})
_TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})
_PROGRESS_THROTTLE_SECONDS = 1.0


def _require_nonblank(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string, got {value!r}")
    return value


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        next_exc = cur.__cause__ if cur.__cause__ is not None else cur.__context__
        cur = next_exc
    return chain


def _extract_request_id(exc: BaseException) -> str | None:
    for item in _iter_exception_chain(exc):
        req_id = getattr(item, "request_id", None)
        if type(req_id) is str and req_id.strip():
            return req_id
    return None


def _is_model_exception(exc: BaseException) -> bool:
    return any(
        isinstance(item, (LMError, LM15Error, ModelGatewayError))
        for item in _iter_exception_chain(exc)
    )


def _is_delivery_exception(exc: BaseException) -> bool:
    for item in _iter_exception_chain(exc):
        if isinstance(item, OSError):
            return True
        if type(item).__name__.endswith("StorageError") or any(
            base.__name__ == "StorageError" for base in type(item).__mro__
        ):
            return True
    return False


class ExecutionInterrupted(Exception):
    """Base exception for confirmed cancellation or failure of an engine execution."""

    def __init__(
        self,
        message: str,
        *,
        run_id: str,
        phase: str,
        partial: PartialResult,
    ) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.phase = phase
        self.partial = partial


class ExecutionCancelled(ExecutionInterrupted):
    """Raised when an execution terminates due to cancellation."""

    def __init__(
        self,
        message: str = "execution cancelled",
        *,
        run_id: str,
        phase: str,
        partial: PartialResult,
    ) -> None:
        super().__init__(message, run_id=run_id, phase=phase, partial=partial)


class ExecutionFailed(ExecutionInterrupted):
    """Raised when an execution terminates due to an unrecoverable error."""

    def __init__(
        self,
        message: str,
        *,
        run_id: str,
        phase: str,
        partial: PartialResult,
        code: str = "EXECUTION",
        candidate_id: str | None = None,
        sample_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message, run_id=run_id, phase=phase, partial=partial)
        self.code = code
        self.candidate_id = candidate_id
        self.sample_id = sample_id
        self.request_id = request_id


class ValidationExecutionFailed(ExecutionFailed, ValueError):
    """Validation failure that satisfies both ``ExecutionFailed`` and ``ValueError`` contracts."""


class ExecutionControl:
    """Thread-safe single-use controller for cooperative search stop and run cancellation."""

    def __init__(self, run_id: str | None = None) -> None:
        if run_id is None:
            resolved_id = f"run-{uuid.uuid4().hex}"
        else:
            resolved_id = _require_nonblank("run_id", run_id)
        self._run_id: str = resolved_id
        self._lock = threading.Lock()
        self._bound: bool = False
        self._mode: ExecutionMode | None = None
        self._state: str | None = None
        self._search_sealed: bool = False
        self._committing: bool = False
        self._terminal: bool = False
        self._stop_requested: bool = False
        self._cancel_requested: bool = False

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    @property
    def cancel_requested(self) -> bool:
        with self._lock:
            return self._cancel_requested

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancel_requested

    def request_stop_search(self) -> bool:
        """Register cooperative search-stop intent during bound search/run VALIDATING or SEARCHING."""
        with self._lock:
            if (
                not self._bound
                or self._terminal
                or self._committing
                or self._cancel_requested
                or self._stop_requested
                or self._search_sealed
                or self._mode not in ("search", "run")
                or self._state not in ("VALIDATING", "SEARCHING")
            ):
                return False
            self._stop_requested = True
            return True

    def request_cancel(self) -> bool:
        """Register run-cancellation intent before binding or while the run is active."""
        with self._lock:
            if self._terminal or self._committing or self._cancel_requested:
                return False
            self._cancel_requested = True
            return True

    def _bind(self, mode: ExecutionMode) -> None:
        with self._lock:
            if self._bound:
                raise ValueError(
                    f"ExecutionControl for run_id={self._run_id!r} is already bound and cannot be reused"
                )
            self._bound = True
            self._mode = mode
            self._state = "VALIDATING"

    def _set_state(self, state: str) -> None:
        with self._lock:
            self._state = state
            if state in _TERMINAL_STATES:
                self._terminal = True

    def _seal_search(self) -> None:
        with self._lock:
            self._search_sealed = True

    def _prepare_success(self, *, committed: bool = False) -> bool:
        """Atomically check cancellation and bar stop/cancel while committing final success."""
        with self._lock:
            if not committed and self._cancel_requested:
                return False
            self._committing = True
            self._search_sealed = True
            return True

    def _finalize(self, terminal_state: str) -> None:
        with self._lock:
            self._state = terminal_state
            self._committing = False
            self._terminal = True


class ExecutionScope:
    """Phase-, role-, and candidate-bound gateway callback handle for a single run."""

    def __init__(
        self,
        context: ExecutionContext,
        *,
        phase: ExecutionPhase,
        role: ModelRole,
        candidate_id: str | None = None,
    ) -> None:
        if phase not in ("SEARCHING", "EVALUATING"):
            raise ValueError(f"invalid scope phase: {phase!r}")
        if role not in ("task", "reflection"):
            raise ValueError(f"invalid scope role: {role!r}")
        if candidate_id is not None:
            _require_nonblank("candidate_id", candidate_id)
        self._context = context
        self.phase: ExecutionPhase = phase
        self.role: ModelRole = role
        self.candidate_id: str | None = candidate_id
        self._closed = False
        self._report_attempts: list[AttemptRecord] | None = None
        self._untracked = 0

    @property
    def closed(self) -> bool:
        with self._context._lock:
            return self._closed

    def close(self) -> None:
        with self._context._lock:
            self._closed = True

    def should_abort(self) -> bool:
        """Read-only abort signal checked by gateways before sending or retrying."""
        with self._context._lock:
            if self._closed:
                return True
            if self._context._state in _TERMINAL_STATES:
                return True
            if self._context._fatal_error is not None:
                return True
            if self.phase == "SEARCHING" and self._context._search_budget_exhausted is not None:
                return True
            return self._context._control.cancel_requested

    def record_interception(self, request_id: str) -> None:
        _require_nonblank("request_id", request_id)
        with self._context._lock:
            if (
                self.phase == "SEARCHING"
                and self._context._search_budget_exhausted is not None
                and not self._context._control.cancel_requested
                and self._context._fatal_error is None
            ):
                self._context._budget_interceptions.add(request_id)
            else:
                self._context._interceptions.add(request_id)

    def record_attempt(self, record: AttemptRecord) -> None:
        if not isinstance(record, AttemptRecord):
            raise TypeError(f"record must be an AttemptRecord, got {type(record).__name__}")
        if record.run_id != self._context.run_id:
            raise ValueError(
                f"AttemptRecord.run_id {record.run_id!r} does not match "
                f"context.run_id {self._context.run_id!r}"
            )
        # Legacy bindable and direct engines do not know about worker-local IDs.
        if self.role == "task":
            cid, sid = self._context._worker_ids()
            candidate = record.candidate_id or cid or self.candidate_id
            sample = record.sample_id or sid
            if (candidate, sample) != (record.candidate_id, record.sample_id):
                record = replace(record, candidate_id=candidate, sample_id=sample)
        self._context._bump_thread_attempt_count()
        with self._context._lock:
            closed = self._closed or self._context._state in _TERMINAL_STATES
            if closed:
                self._context._late_ledger.record(record)
            elif self._context._ledger.record(record) and self._report_attempts is not None:
                self._report_attempts.append(record)

    def record_untracked_request(self) -> None:
        with self._context._lock:
            if not self._closed and self._context._state not in _TERMINAL_STATES:
                self._untracked += 1
                self._context._increment_untracked_request(self.role)

    def _report_statistics(self) -> RuntimeStatistics:
        with self._context._lock:
            assert self._report_attempts is not None
            attempts = tuple(self._report_attempts)
            count = len({a.request_id for a in attempts}) + self._untracked
            return RuntimeStatistics(task_requests=count, attempts=attempts)

    def record_failure(self, exc: Exception) -> None:
        if not isinstance(exc, Exception):
            raise TypeError(f"failure must be an Exception, got {type(exc).__name__}")
        if isinstance(exc, (ExecutionCancelled, ModelRequestCancelled)):
            return
        with self._context._lock:
            if self._closed or self._context._state in _TERMINAL_STATES:
                return
            if self._context._fatal_error is None:
                self._context._fatal_error = exc
                self._context._fatal_code = "MODEL"
                cid, sid = self._context._worker_ids() if self.role == "task" else (None, None)
                self._context._fatal_candidate_id = cid or self.candidate_id
                self._context._fatal_sample_id = sid
                self._context._fatal_request_id = _extract_request_id(exc)

    def record_budget_exhausted(self, exc: Exception) -> None:
        """Latch search-phase gateway budget exhaustion without poisoning fatal error state."""
        if not isinstance(exc, Exception):
            raise TypeError(f"budget exhaustion must be an Exception, got {type(exc).__name__}")
        if self.phase != "SEARCHING":
            self.record_failure(exc)
            return
        with self._context._lock:
            if self._closed or self._context._state in _TERMINAL_STATES:
                return
            if self._context._search_budget_exhausted is None:
                self._context._search_budget_exhausted = exc


class _DirectEngineWrapper:
    """Wraps a non-bindable sync DSPy engine (including DummyLM/SpyDummyLM) without mutating it."""

    def __init__(
        self,
        inner: Any,
        scope: ExecutionScope,
        context: ExecutionContext,
    ) -> None:
        self._inner = inner
        self._scope = scope
        self._context = context

    def complete(self, request: Request) -> Response:
        request_id = f"req-{uuid.uuid4().hex}"
        if self._scope.should_abort():
            self._scope.record_interception(request_id)
            raise ModelRequestCancelled(request_id)

        attempt_id = f"att-{uuid.uuid4().hex}"
        started = time.monotonic()
        try:
            response = self._inner.complete(request)
        except Exception as exc:
            elapsed = max(0.0, time.monotonic() - started)
            if isinstance(exc, ModelRequestCancelled):
                raise
            raw_usage = getattr(exc, "usage", None)
            usage = _from_dspy_usage(raw_usage)
            self._scope.record_attempt(
                AttemptRecord(
                    run_id=self._context.run_id,
                    phase=self._scope.phase,
                    role=self._scope.role,
                    model=_model_name(request) or "unknown",
                    request_id=request_id,
                    attempt_id=attempt_id,
                    attempt_no=1,
                    outcome="error",
                    usage=usage,
                    elapsed_seconds=elapsed,
                    candidate_id=self._scope.candidate_id,
                    error_code=type(exc).__name__,
                )
            )
            self._scope.record_failure(exc)
            raise

        elapsed = max(0.0, time.monotonic() - started)
        raw_usage = getattr(response, "usage", None)
        usage = _from_dspy_usage(raw_usage)
        raw_provider_id = getattr(response, "id", None)
        provider_id = (
            raw_provider_id
            if type(raw_provider_id) is str and raw_provider_id.strip()
            else None
        )
        self._scope.record_attempt(
            AttemptRecord(
                run_id=self._context.run_id,
                phase=self._scope.phase,
                role=self._scope.role,
                model=_model_name(request) or "unknown",
                response_model=_model_name(response),
                request_id=request_id,
                attempt_id=attempt_id,
                attempt_no=1,
                outcome="ok",
                usage=usage,
                elapsed_seconds=elapsed,
                provider_request_id=provider_id,
                candidate_id=self._scope.candidate_id,
            )
        )
        return response

    def close(self) -> None:
        # Borrowed engines are owned by the caller, never closed by the runtime.
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _GatewayEngineWrapper:
    """Thin adapter around a bound gateway backend preserving fallback counts and capabilities."""

    def __init__(
        self,
        bound: Any,
        scope: ExecutionScope,
        context: ExecutionContext,
        *,
        profiled_task: bool,
    ) -> None:
        self._bound = bound
        self._scope = scope
        self._context = context
        self._sprint_profiled_task = profiled_task

    def complete(self, request: Request) -> Response:
        before_thread_attempts = self._context._get_thread_attempt_count()
        metered = getattr(self._bound, "_metered_transport", False)
        try:
            response = self._bound.complete(request)
        except Exception as exc:
            chain = _iter_exception_chain(exc)
            is_cancel = any(isinstance(e, ModelRequestCancelled) for e in chain)
            budget_exc = next(
                (e for e in chain if isinstance(e, ModelBudgetExhaustedError)),
                None,
            )
            if not is_cancel:
                if not metered and self._context._get_thread_attempt_count() == before_thread_attempts:
                    self._scope.record_untracked_request()
                if budget_exc is not None:
                    self._scope.record_budget_exhausted(budget_exc)
                else:
                    self._scope.record_failure(exc)
            raise

        if not metered and self._context._get_thread_attempt_count() == before_thread_attempts:
            self._scope.record_untracked_request()
        return response

    def close(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._bound, name)


def _model_name(obj: Any) -> str | None:
    model = getattr(obj, "model", None)
    return model if type(model) is str and model.strip() else None


class ExecutionContext:
    """Isolated per-run runtime context managing control, state, events, LM binding, and usage."""

    def __init__(
        self,
        *,
        task_lm: Any = None,
        reflection_lm: Any = None,
        task_adapter: Any = None,
        gateway: ModelGateway | None = None,
        task_model_id: str | None = None,
        task_inference: InferenceSpec | None = None,
        task_capabilities: ModelCapabilities | None = None,
        reflection_model_id: str | None = None,
        reflection_inference: InferenceSpec | None = None,
        reflection_capabilities: ModelCapabilities | None = None,
        runtime: RuntimeConfig | None = None,
        control: ExecutionControl | None = None,
        event_handler: EventHandler | Callable[[OptimizationEvent], None] | None = None,
        mode: ExecutionMode | None = None,
    ) -> None:
        if task_lm is not None and task_model_id is not None:
            raise ValueError("provide either task_lm or task_model_id, not both")
        if reflection_lm is not None and reflection_model_id is not None:
            raise ValueError("provide either reflection_lm or reflection_model_id, not both")
        if task_model_id is not None:
            _require_nonblank("task_model_id", task_model_id)
        if reflection_model_id is not None:
            _require_nonblank("reflection_model_id", reflection_model_id)
        if task_inference is not None and not isinstance(task_inference, InferenceSpec):
            raise TypeError(
                f"task_inference must be an InferenceSpec or None, "
                f"got {type(task_inference).__name__}"
            )
        if reflection_inference is not None and not isinstance(reflection_inference, InferenceSpec):
            raise TypeError(
                f"reflection_inference must be an InferenceSpec or None, "
                f"got {type(reflection_inference).__name__}"
            )
        if task_capabilities is not None and not isinstance(task_capabilities, ModelCapabilities):
            raise TypeError(
                f"task_capabilities must be a ModelCapabilities or None, "
                f"got {type(task_capabilities).__name__}"
            )
        if reflection_capabilities is not None and not isinstance(
            reflection_capabilities, ModelCapabilities
        ):
            raise TypeError(
                f"reflection_capabilities must be a ModelCapabilities or None, "
                f"got {type(reflection_capabilities).__name__}"
            )

        resolved_gateway: ModelGateway | None
        if gateway is None:
            resolved_gateway = None
        elif isinstance(gateway, ModelGateway):
            resolved_gateway = gateway
        else:
            raise TypeError(
                f"gateway must implement ModelGateway or be None, got {type(gateway).__name__}"
            )

        if (task_model_id is not None or reflection_model_id is not None) and resolved_gateway is None:
            raise ValueError("gateway is required when task_model_id or reflection_model_id is provided")

        resolved_runtime = RuntimeConfig() if runtime is None else runtime
        if not isinstance(resolved_runtime, RuntimeConfig):
            raise TypeError(
                f"runtime must be a RuntimeConfig or None, got {type(resolved_runtime).__name__}"
            )

        resolved_control = ExecutionControl() if control is None else control
        if not isinstance(resolved_control, ExecutionControl):
            raise TypeError(
                f"control must be an ExecutionControl or None, "
                f"got {type(resolved_control).__name__}"
            )

        if event_handler is not None and not callable(event_handler):
            raise TypeError(
                f"event_handler must be callable or None, got {type(event_handler).__name__}"
            )

        if mode is None:
            resolved_mode: ExecutionMode = (
                "search"
                if (reflection_lm is not None or reflection_model_id is not None)
                else "evaluate"
            )
        else:
            if mode not in _VALID_MODES:
                raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {mode!r}")
            resolved_mode = mode

        resolved_control._bind(resolved_mode)

        self._lock = threading.Lock()
        self._lm_init_lock = threading.Lock()
        self._thread_local = threading.local()
        self._start_monotonic: float = time.monotonic()
        self._mode: ExecutionMode = resolved_mode
        self._state: str = "VALIDATING"
        self._success_prepared: bool = False
        self._success_committed: bool = False
        self._runtime: RuntimeConfig = resolved_runtime
        self._control: ExecutionControl = resolved_control
        self._event_handler = event_handler
        self._gateway: ModelGateway | None = resolved_gateway
        self._task_model_id: str | None = task_model_id
        self._task_inference: InferenceSpec = (
            InferenceSpec() if task_inference is None else task_inference
        )
        self._task_capabilities: ModelCapabilities | None = task_capabilities
        self._reflection_model_id: str | None = reflection_model_id
        self._reflection_inference: InferenceSpec = (
            InferenceSpec() if reflection_inference is None else reflection_inference
        )
        self._reflection_capabilities: ModelCapabilities | None = reflection_capabilities

        # Raw LMs / templates stored lazily; binding occurs only on first access.
        self._raw_task_lm: Any = task_lm
        self._raw_reflection_lm: Any = reflection_lm
        self._bound_task_lm: Any = None
        self._bound_reflection_lm: Any = None
        self._instrumented_ids: WeakValueDictionary[int, BaseLM] = WeakValueDictionary()
        self._task_adapter: Any = task_adapter

        # Gateway scopes, attempt ledgers, interceptions, and error state.
        self._scopes: list[ExecutionScope] = []
        self._ledger = AttemptLedger(run_id=resolved_control.run_id)
        self._late_ledger = AttemptLedger(run_id=resolved_control.run_id)
        self._untracked_task_requests: int = 0
        self._untracked_reflection_requests: int = 0
        self._interceptions: set[str] = set()
        self._budget_interceptions: set[str] = set()
        self._search_budget_exhausted: Exception | None = None
        self._fatal_error: Exception | None = None
        self._fatal_code: str | None = None
        self._fatal_candidate_id: str | None = None
        self._fatal_sample_id: str | None = None
        self._fatal_request_id: str | None = None

        # Partial result and progress tracking.
        self._sealed_search: SearchResult | None = None
        self._completed_reports: list[Any] = []
        self._active_candidate_id: str | None = None
        self._completed_samples: int = 0
        self._expected_samples: int | None = None

        self._search_iteration: int = 0
        self._search_metric_calls: int | None = None
        self._search_max_metric_calls: int | None = None
        self._search_candidates: set[str] = set()
        self._search_best_val: float | None = None
        self._search_stop_reason: str | None = None

        self._eval_program_count: int = 0
        self._eval_completed_rows: int = 0
        self._eval_expected_rows: int = 0

        # Event sequencing and nonfatal listener error diagnostics.
        self._seq: int = 0
        self._events_closed: bool = False
        self._event_errors: list[str] = []
        self._last_progress_time: float | None = None
        self._last_progress_snapshot: OptimizationProgress | None = None

        # Emit initial VALIDATING state transition and progress snapshot.
        self._deliver_events(
            self._prepare_state_events(previous=None, new_state="VALIDATING", error_code=None)
        )

    @property
    def run_id(self) -> str:
        return self._control.run_id

    @property
    def control(self) -> ExecutionControl:
        return self._control

    @property
    def runtime(self) -> RuntimeConfig:
        return self._runtime

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def event_handler(self) -> Any:
        return self._event_handler

    @property
    def event_errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._event_errors)

    @property
    def late_attempts(self) -> tuple[AttemptRecord, ...]:
        return self._late_ledger.snapshot()

    @property
    def task_adapter(self) -> Any:
        return self._task_adapter

    @task_adapter.setter
    def task_adapter(self, value: Any) -> None:
        self._task_adapter = value

    @property
    def gateway(self) -> ModelGateway | None:
        return self._gateway

    @property
    def task_model_id(self) -> str | None:
        return self._task_model_id

    @property
    def task_inference(self) -> InferenceSpec:
        return self._task_inference

    @property
    def task_capabilities(self) -> ModelCapabilities | None:
        return self._task_capabilities

    @property
    def reflection_model_id(self) -> str | None:
        return self._reflection_model_id

    @property
    def reflection_inference(self) -> InferenceSpec:
        return self._reflection_inference

    @property
    def reflection_capabilities(self) -> ModelCapabilities | None:
        return self._reflection_capabilities

    def bind_model(
        self,
        model_id: str,
        inference: InferenceSpec | None = None,
        *,
        capabilities: ModelCapabilities | None = None,
        phase: ExecutionPhase,
        role: ModelRole,
        candidate_id: str | None = None,
    ) -> BaseLM:
        """Bind ``(model_id, inference)`` via this context's host ``ModelGateway``."""
        if self._gateway is None:
            raise ValueError("ExecutionContext has no configured ModelGateway")
        template = create_template_lm(
            self._gateway,
            model_id,
            InferenceSpec() if inference is None else inference,
            capabilities=capabilities,
            role=role,
        )
        return self._instrument_lm(
            template,
            role=role,
            phase=phase,
            candidate_id=candidate_id,
        )

    @property
    def task_lm(self) -> Any:
        with self._lock:
            if self._raw_task_lm is None and self._task_model_id is None:
                return None
            if self._bound_task_lm is not None:
                return self._bound_task_lm

        with self._lm_init_lock:
            with self._lock:
                if self._raw_task_lm is None and self._task_model_id is None:
                    return None
                if self._bound_task_lm is not None:
                    return self._bound_task_lm
                if self._raw_task_lm is None and self._task_model_id is not None:
                    assert self._gateway is not None
                    self._raw_task_lm = create_template_lm(
                        self._gateway,
                        self._task_model_id,
                        self._task_inference,
                        capabilities=self._task_capabilities,
                        role="task",
                    )
                raw = self._raw_task_lm
                phase = self._default_phase_for_role("task")
                candidate_id = self._active_candidate_id if phase == "EVALUATING" else None

            instrumented = self._instrument_lm(
                raw,
                role="task",
                phase=phase,
                candidate_id=candidate_id,
            )
            with self._lock:
                if self._raw_task_lm is raw and self._bound_task_lm is None:
                    self._bound_task_lm = instrumented
                return self._bound_task_lm if self._raw_task_lm is raw else instrumented

    @task_lm.setter
    def task_lm(self, value: Any) -> None:
        with self._lm_init_lock, self._lock:
            if value is not None and value is self._bound_task_lm:
                return
            self._task_model_id = None
            self._task_capabilities = None
            self._raw_task_lm = value
            self._bound_task_lm = (
                value if (value is not None and id(value) in self._instrumented_ids) else None
            )

    @property
    def reflection_lm(self) -> Any:
        with self._lock:
            if self._raw_reflection_lm is None and self._reflection_model_id is None:
                return None
            if self._bound_reflection_lm is not None:
                return self._bound_reflection_lm

        with self._lm_init_lock:
            with self._lock:
                if self._raw_reflection_lm is None and self._reflection_model_id is None:
                    return None
                if self._bound_reflection_lm is not None:
                    return self._bound_reflection_lm
                if self._raw_reflection_lm is None and self._reflection_model_id is not None:
                    assert self._gateway is not None
                    self._raw_reflection_lm = create_template_lm(
                        self._gateway,
                        self._reflection_model_id,
                        self._reflection_inference,
                        capabilities=self._reflection_capabilities,
                        role="reflection",
                    )
                raw = self._raw_reflection_lm

            instrumented = self._instrument_lm(
                raw,
                role="reflection",
                phase="SEARCHING",
                candidate_id=None,
            )
            with self._lock:
                if self._raw_reflection_lm is raw and self._bound_reflection_lm is None:
                    self._bound_reflection_lm = instrumented
                return self._bound_reflection_lm if self._raw_reflection_lm is raw else instrumented

    @reflection_lm.setter
    def reflection_lm(self, value: Any) -> None:
        with self._lm_init_lock, self._lock:
            if value is not None and value is self._bound_reflection_lm:
                return
            self._reflection_model_id = None
            self._reflection_capabilities = None
            self._raw_reflection_lm = value
            self._bound_reflection_lm = (
                value if (value is not None and id(value) in self._instrumented_ids) else None
            )

    def _bump_thread_attempt_count(self) -> None:
        self._thread_local.attempt_count = getattr(self._thread_local, "attempt_count", 0) + 1

    def _get_thread_attempt_count(self) -> int:
        return int(getattr(self._thread_local, "attempt_count", 0))

    def _worker_ids(self) -> tuple[str | None, str | None]:
        return getattr(self._thread_local, "prediction", (None, None))

    @contextmanager
    def prediction_scope(
        self, candidate_id: str | None, sample_id: str | None
    ) -> Iterator[None]:
        """Bind IDs only around this worker's task calls, including retries."""
        previous = self._worker_ids()
        with _model_call_scope(sample_id=sample_id, candidate_id=candidate_id):
            self._thread_local.prediction = (candidate_id, sample_id)
            try:
                yield
            finally:
                self._thread_local.prediction = previous

    def _default_phase_for_role(self, role: ModelRole) -> ExecutionPhase:
        if role == "reflection":
            return "SEARCHING"
        if self._state == "SEARCHING":
            return "SEARCHING"
        if self._state == "EVALUATING":
            return "EVALUATING"
        return "SEARCHING" if self._mode in ("search", "run") else "EVALUATING"

    def _increment_untracked_request(self, role: ModelRole) -> None:
        if role == "task":
            self._untracked_task_requests += 1
        else:
            self._untracked_reflection_requests += 1

    def scope(
        self,
        phase: ExecutionPhase,
        role: ModelRole,
        candidate_id: str | None = None,
    ) -> ExecutionScope:
        """Create and register a gateway callback scope bound to ``(phase, role, candidate_id)``."""
        new_scope = ExecutionScope(
            self,
            phase=phase,
            role=role,
            candidate_id=candidate_id,
        )
        with self._lock:
            if self._state in _TERMINAL_STATES:
                new_scope._closed = True
            self._scopes.append(new_scope)
        return new_scope

    def close_scopes(self, *, phase: ExecutionPhase | None = None) -> None:
        """Atomically close active gateway scopes (optionally filtered by phase)."""
        with self._lock:
            for item in self._scopes:
                if phase is None or item.phase == phase:
                    item._closed = True

    def _instrument_lm(
        self,
        template: Any,
        *,
        role: ModelRole,
        phase: ExecutionPhase,
        candidate_id: str | None,
        scope: ExecutionScope | None = None,
    ) -> Any:
        if template is None:
            return None
        with self._lock:
            if id(template) in self._instrumented_ids:
                return template
        if not isinstance(template, BaseLM):
            return template

        engine = template.engine
        if scope is None:
            scope = self.scope(phase, role, candidate_id)
        if is_bindable_engine(engine):
            bind_kwargs: dict[str, Any] = {
                "run_id": self.run_id,
                "phase": phase,
                "role": role,
                "candidate_id": candidate_id,
                "cancelled": scope.should_abort,
                "on_cancel": scope.record_interception,
                "on_attempt": scope.record_attempt,
                "on_failure": scope.record_failure,
                "on_budget_exhausted": scope.record_budget_exhausted,
            }
            profiled = isinstance(engine, _HostGatewayEngine)
            bound_backend = engine.bind(**bind_kwargs)
            if not callable(getattr(bound_backend, "complete", None)):
                raise TypeError(
                    "gateway bind(...) must return an engine implementing complete(Request)"
                )
            wrapper: Any = _GatewayEngineWrapper(
                bound_backend, scope, self, profiled_task=profiled and role == "task",
            )
            isolated = BaseLM.copy(template, engine=wrapper, cache=False, num_retries=0)
        elif engine is not None and not isinstance(engine, str):
            wrapper = _DirectEngineWrapper(engine, scope, self)
            # Use BaseLM.copy directly so DummyLM/SpyDummyLM do not discard our wrapper
            # while still keeping the original script iterator and spy engine intact.
            isolated = BaseLM.copy(template, engine=wrapper, cache=False, num_retries=0)
        else:
            raise TypeError(
                "Legacy external string-engine dspy.LM injection is no longer supported; "
                "inject a ModelGateway implementation and pass model_id/InferenceSpec instead."
            )

        with self._lock:
            self._instrumented_ids[id(isolated)] = isolated
        return isolated

    def enter_phase(self, phase: ExecutionPhase) -> None:
        """Transition lifecycle state to ``SEARCHING`` or ``EVALUATING``."""
        if phase not in ("SEARCHING", "EVALUATING"):
            raise ValueError(f"invalid active phase: {phase!r}")
        self.check()
        events_to_send: list[OptimizationEvent] = []
        with self._lock:
            if self._fatal_error is not None:
                fatal_exc = self._build_fatal_exception_locked()
                cause = self._fatal_error
                raise fatal_exc from cause
            if self._state == phase:
                return
            if self._state in _TERMINAL_STATES:
                raise RuntimeError(
                    f"cannot transition from terminal state {self._state!r} to {phase!r}"
                )
            allowed = {
                "search": {("VALIDATING", "SEARCHING")},
                "run": {("VALIDATING", "SEARCHING"), ("SEARCHING", "EVALUATING")},
                "evaluate": {("VALIDATING", "EVALUATING")},
            }[self._mode]
            if (self._state, phase) not in allowed:
                raise ValueError(
                    f"invalid transition {self._state!r} -> {phase!r} for mode {self._mode!r}"
                )
            previous = self._state
            if phase == "SEARCHING" and self._search_metric_calls is None:
                # The workflow can enter SEARCHING before GEPA announces its limit.
                self._search_metric_calls = 0
            if previous == "SEARCHING" and phase == "EVALUATING":
                for item in self._scopes:
                    if item.phase == "SEARCHING":
                        item._closed = True
                self._bound_task_lm = None
            self._state = phase
            self._control._set_state(phase)
            events_to_send = self._prepare_state_events(
                previous=previous, new_state=phase, error_code=None
            )
        self._deliver_events(events_to_send)

    def seal_search(self, result: SearchResult) -> None:
        """Validate exit status, close SEARCHING scopes, and preserve sealed SearchResult."""
        with self._lock:
            if self._fatal_error is not None:
                fatal_exc = self._build_fatal_exception_locked()
                cause = self._fatal_error
                raise fatal_exc from cause
            if self._control.cancel_requested:
                phase = self._state
                partial = self._build_partial_locked()
                raise ExecutionCancelled(
                    "execution cancelled before sealing search",
                    run_id=self.run_id,
                    phase=phase,
                    partial=partial,
                )
            for item in self._scopes:
                if item.phase == "SEARCHING":
                    item._closed = True
            self._control._seal_search()
            self._sealed_search = result
            self._search_stop_reason = getattr(result.statistics, "stop_reason", None)
            self._search_metric_calls = getattr(result.statistics, "metric_calls", None)

    def record_completed_report(self, report: Any) -> None:
        with self._lock:
            self._completed_reports.append(report)
            self._active_candidate_id = None
            self._bound_task_lm = None
            self._completed_samples = 0
            self._expected_samples = None

    def set_active_evaluation(
        self,
        candidate_id: str | None,
        *,
        completed_samples: int = 0,
        expected_samples: int | None = None,
        program_count: int | None = None,
        expected_rows: int | None = None,
    ) -> None:
        with self._lm_init_lock, self._lock:
            if candidate_id != self._active_candidate_id:
                self._bound_task_lm = None
            self._active_candidate_id = candidate_id
            self._completed_samples = completed_samples
            self._expected_samples = expected_samples
            if program_count is not None:
                self._eval_program_count = program_count
            if expected_rows is not None:
                self._eval_expected_rows = expected_rows

    def _build_fatal_exception_locked(self) -> ExecutionFailed:
        assert self._fatal_error is not None
        if isinstance(self._fatal_error, ExecutionFailed):
            return self._fatal_error
        partial = self._build_partial_locked()
        code = self._fatal_code or self._classify_error_code(self._fatal_error, self._state)
        return ExecutionFailed(
            str(self._fatal_error) or type(self._fatal_error).__name__,
            run_id=self.run_id,
            phase=self._state,
            partial=partial,
            code=code,
            candidate_id=self._fatal_candidate_id,
            sample_id=self._fatal_sample_id,
            request_id=self._fatal_request_id,
        )

    def prepare_success(self, *, committed: bool = False) -> None:
        """Adjudicate final success and atomically bar stop/cancel controls before CAS commit.

        When ``committed=True`` (idempotent redelivery of an already-committed result),
        late cancellation is ignored while controls are barred.
        """
        with self._lock:
            if self._state == "SUCCEEDED":
                self._success_prepared = True
                if committed:
                    self._success_committed = True
                return
            if self._state in ("FAILED", "CANCELLED"):
                raise RuntimeError(
                    f"cannot prepare success from terminal state {self._state!r}"
                )

            if not committed:
                if self._fatal_error is not None:
                    fatal_exc = self._build_fatal_exception_locked()
                    cause = self._fatal_error
                    raise fatal_exc from cause
                if not self._control._prepare_success(committed=False):
                    raise ExecutionCancelled(
                        "execution cancelled before final commit",
                        run_id=self.run_id,
                        phase=self._state,
                        partial=self._build_partial_locked(),
                    )
            else:
                self._control._prepare_success(committed=True)

            for item in self._scopes:
                item._closed = True
            self._success_prepared = True
            if committed:
                self._success_committed = True

    def check(self) -> None:
        """Raise ``ExecutionFailed`` on detected fatal errors or ``ExecutionCancelled`` on cancel."""
        with self._lock:
            if self._success_committed or self._state == "SUCCEEDED":
                return
            if self._fatal_error is not None:
                fatal_exc = self._build_fatal_exception_locked()
                cause = self._fatal_error
                raise fatal_exc from cause
            if self._state == "FAILED":
                raise ExecutionFailed(
                    "execution already failed",
                    run_id=self.run_id,
                    phase=self._state,
                    partial=self._build_partial_locked(),
                )
            if self._control.cancel_requested or self._state == "CANCELLED":
                raise ExecutionCancelled(
                    "execution cancelled",
                    run_id=self.run_id,
                    phase=self._state,
                    partial=self._build_partial_locked(),
                )

    @contextmanager
    def bind_evaluation(
        self, candidate_id: str, adapter: Any
    ) -> Iterator[tuple[Callable[[Any, dspy.Example], dspy.Prediction], Callable[[], RuntimeStatistics]]]:
        """Bind one LM and one report ledger for all workers of this evaluation."""
        self.check()
        scope = self.scope("EVALUATING", "task", candidate_id)
        scope._report_attempts = []
        try:
            template = self._raw_task_lm
            if self._task_model_id is not None:
                assert self._gateway is not None
                template = create_template_lm(
                    self._gateway,
                    self._task_model_id,
                    self._task_inference,
                    capabilities=self._task_capabilities,
                    role="task",
                )
            lm = self._instrument_lm(
                template, role="task", phase="EVALUATING", candidate_id=candidate_id, scope=scope,
            )

            def predict(program: Any, row: dspy.Example) -> dspy.Prediction:
                return self._predict(program, row, lm, adapter, candidate_id)

            yield predict, scope._report_statistics
        finally:
            scope.close()
            scope._report_attempts = None

    def predict(self, program: Any, row: dspy.Example) -> dspy.Prediction:
        """Execute ``program(**row.inputs())`` inside an isolated per-thread ``dspy.context``."""
        self.check()
        return self._predict(program, row, self.task_lm, self.task_adapter, None)

    def _predict(
        self, program: Any, row: dspy.Example, lm: Any, adapter: Any, candidate_id: str | None
    ) -> dspy.Prediction:
        self.check()
        events_to_send: list[OptimizationEvent] = []
        with self._lock:
            if self._state == "VALIDATING" and self._mode == "evaluate":
                self._state = "EVALUATING"
                self._control._set_state("EVALUATING")
                events_to_send = self._prepare_state_events(
                    previous="VALIDATING", new_state="EVALUATING", error_code=None
                )
        if events_to_send:
            self._deliver_events(events_to_send)

        if adapter is None:
            adapter = dspy.JSONAdapter()
        try:
            with (
                self.prediction_scope(candidate_id, row.get("sample_id")),
                dspy.context(lm=lm, adapter=adapter, disable_history=True, trace=[]),
            ):
                result = program(**row.inputs())
        except Exception as exc:
            if self._is_cancellation_exception(exc):
                with self._lock:
                    phase = self._state
                    partial = self._build_partial_locked()
                raise ExecutionCancelled(
                    "execution cancelled during model request",
                    run_id=self.run_id,
                    phase=phase,
                    partial=partial,
                ) from exc
            raise

        with self._lock:
            if self._state == "EVALUATING":
                self._completed_samples += 1
                self._eval_completed_rows += 1
        return result

    def statistics(self) -> RuntimeStatistics:
        """Return an immutable snapshot of deduplicated attempts and role request counts."""
        with self._lock:
            return self._statistics_locked()

    def _statistics_locked(self) -> RuntimeStatistics:
        attempts = self._ledger.snapshot()
        task_req_ids = {rec.request_id for rec in attempts if rec.role == "task"}
        refl_req_ids = {rec.request_id for rec in attempts if rec.role == "reflection"}
        return RuntimeStatistics(
            task_requests=len(task_req_ids) + self._untracked_task_requests,
            reflection_requests=len(refl_req_ids) + self._untracked_reflection_requests,
            attempts=attempts,
        )

    def partial_result(self) -> PartialResult:
        with self._lock:
            return self._build_partial_locked()

    def _build_partial_locked(self) -> PartialResult:
        return PartialResult(
            search=self._sealed_search,
            completed_reports=tuple(self._completed_reports),
            active_candidate_id=self._active_candidate_id,
            completed_samples=self._completed_samples,
            expected_samples=self._expected_samples,
            runtime_statistics=self._statistics_locked(),
        )

    def emit(self, stage: str, **details: Any) -> None:
        """Emit a versioned event to ``event_handler``; handler errors are always nonfatal."""
        _require_nonblank("stage", stage)
        events_to_send: list[OptimizationEvent] = []
        with self._lock:
            if self._events_closed:
                return

            budget_started = False
            if (
                stage.lower() == "optimization_started"
                and self._state in ("VALIDATING", "SEARCHING")
                and self._mode in ("search", "run")
            ):
                if details.get("max_metric_calls") is not None:
                    self._search_max_metric_calls = int(details["max_metric_calls"])
                if details.get("metric_calls") is not None:
                    self._search_metric_calls = int(details["metric_calls"])
                if self._state == "VALIDATING":
                    self._state = "SEARCHING"
                    self._control._set_state("SEARCHING")
                    events_to_send.extend(
                        self._prepare_state_events(
                            previous="VALIDATING", new_state="SEARCHING", error_code=None
                        )
                    )
                else:
                    # Managed runs enter SEARCHING before GEPA announces its budget.
                    budget_started = details.get("metric_calls") is not None or (
                        details.get("max_metric_calls") is not None
                    )

            kind, payload, immediate_progress, throttled_progress = self._build_event_locked(
                stage, details
            )
            events_to_send.append(self._make_event_locked(kind, payload))

            if immediate_progress or budget_started:
                events_to_send.append(self._make_progress_event_locked(immediate=True))
            elif throttled_progress:
                maybe_prog = self._maybe_make_throttled_progress_locked()
                if maybe_prog is not None:
                    events_to_send.append(maybe_prog)

        self._deliver_events(events_to_send)

    def fail(self, exc: Exception) -> Exception:
        """Commit terminal failure/cancellation state once and RETURN the public exception."""
        if not isinstance(exc, Exception):
            raise TypeError(f"exc must be an Exception, got {type(exc).__name__}")

        events_to_send: list[OptimizationEvent] = []
        with self._lock:
            previous_state = self._state
            already_terminal = previous_state in _TERMINAL_STATES
            partial = self._build_partial_locked()

            # Adjudication: recorded fatal error takes precedence over cancellation.
            recorded_fatal = self._fatal_error
            if recorded_fatal is not None and not isinstance(exc, ExecutionFailed):
                is_cancel = False
                source_exc: Exception = recorded_fatal
                explicit_code = self._fatal_code
                explicit_cid = self._fatal_candidate_id
                explicit_req_id = self._fatal_request_id
            else:
                is_cancel = self._is_cancellation_exception_locked(exc)
                source_exc = exc
                explicit_code = None
                explicit_cid = self._active_candidate_id
                explicit_req_id = _extract_request_id(exc)

            if is_cancel:
                terminal_state = "CANCELLED"
                error_code: str | None = None
                if isinstance(exc, ExecutionCancelled):
                    result_exc: Exception = exc
                else:
                    result_exc = ExecutionCancelled(
                        str(exc) or "execution cancelled",
                        run_id=self.run_id,
                        phase=previous_state,
                        partial=partial,
                    )
            else:
                terminal_state = "FAILED"
                if isinstance(source_exc, ExecutionFailed):
                    result_exc = source_exc
                    error_code = source_exc.code
                elif previous_state == "VALIDATING" and isinstance(source_exc, ValueError):
                    error_code = "VALIDATION"
                    result_exc = ValidationExecutionFailed(
                        str(source_exc),
                        run_id=self.run_id,
                        phase=previous_state,
                        partial=partial,
                        code="VALIDATION",
                        candidate_id=explicit_cid,
                        request_id=explicit_req_id,
                    )
                else:
                    error_code = explicit_code or self._classify_error_code(
                        source_exc, previous_state
                    )
                    result_exc = ExecutionFailed(
                        str(source_exc) or type(source_exc).__name__,
                        run_id=self.run_id,
                        phase=previous_state,
                        partial=partial,
                        code=error_code,
                        candidate_id=explicit_cid,
                        sample_id=self._fatal_sample_id,
                        request_id=explicit_req_id,
                    )

            if not already_terminal:
                for item in self._scopes:
                    item._closed = True
                self._success_prepared = False
                self._success_committed = False
                self._state = terminal_state
                self._control._finalize(terminal_state)
                events_to_send = self._prepare_terminal_events_locked(
                    previous=previous_state,
                    terminal_state=terminal_state,
                    error_code=error_code,
                )
                self._events_closed = True

        self._deliver_events(events_to_send)
        return result_exc

    def finish(self) -> None:
        """Adjudicate final completion, commit terminal ``SUCCEEDED``, and return ``None``."""
        events_to_send: list[OptimizationEvent] = []
        interrupt_exc: Exception | None = None
        fatal_cause: Exception | None = None

        with self._lock:
            if self._state == "SUCCEEDED":
                return
            if self._state in ("FAILED", "CANCELLED"):
                raise RuntimeError(
                    f"cannot finish execution already in terminal state {self._state!r}"
                )

            previous_state = self._state
            if self._success_prepared:
                # Success was already adjudicated/committed via prepare_success():
                # never raise or contradict the committed result.
                if previous_state == "VALIDATING" and self._mode == "evaluate":
                    self._state = "EVALUATING"
                    self._control._set_state("EVALUATING")
                    events_to_send.extend(
                        self._prepare_state_events(
                            previous="VALIDATING", new_state="EVALUATING", error_code=None
                        )
                    )
                    previous_state = "EVALUATING"
                for item in self._scopes:
                    item._closed = True
                self._state = "SUCCEEDED"
                self._control._finalize("SUCCEEDED")
                events_to_send.extend(
                    self._prepare_terminal_events_locked(
                        previous=previous_state,
                        terminal_state="SUCCEEDED",
                        error_code=None,
                    )
                )
                self._events_closed = True
            elif self._fatal_error is not None:
                fatal_cause = self._fatal_error
                interrupt_exc = self._build_fatal_exception_locked()
                code = interrupt_exc.code
                for item in self._scopes:
                    item._closed = True
                self._state = "FAILED"
                self._control._finalize("FAILED")
                events_to_send = self._prepare_terminal_events_locked(
                    previous=previous_state,
                    terminal_state="FAILED",
                    error_code=code,
                )
                self._events_closed = True
            elif not self._control._prepare_success(committed=False):
                partial = self._build_partial_locked()
                interrupt_exc = ExecutionCancelled(
                    "execution cancelled before completion",
                    run_id=self.run_id,
                    phase=previous_state,
                    partial=partial,
                )
                for item in self._scopes:
                    item._closed = True
                self._state = "CANCELLED"
                self._control._finalize("CANCELLED")
                events_to_send = self._prepare_terminal_events_locked(
                    previous=previous_state,
                    terminal_state="CANCELLED",
                    error_code=None,
                )
                self._events_closed = True
            else:
                if previous_state == "VALIDATING" and self._mode == "evaluate":
                    self._state = "EVALUATING"
                    self._control._set_state("EVALUATING")
                    events_to_send.extend(
                        self._prepare_state_events(
                            previous="VALIDATING", new_state="EVALUATING", error_code=None
                        )
                    )
                    previous_state = "EVALUATING"
                for item in self._scopes:
                    item._closed = True
                self._state = "SUCCEEDED"
                self._control._finalize("SUCCEEDED")
                events_to_send.extend(
                    self._prepare_terminal_events_locked(
                        previous=previous_state,
                        terminal_state="SUCCEEDED",
                        error_code=None,
                    )
                )
                self._events_closed = True

        self._deliver_events(events_to_send)
        if interrupt_exc is not None:
            if fatal_cause is not None and isinstance(interrupt_exc, ExecutionFailed):
                raise interrupt_exc from fatal_cause
            raise interrupt_exc
        return

    @property
    def budget_exhausted_error(self) -> Exception | None:
        """Return the active SEARCHING-phase gateway budget error, if latched."""
        with self._lock:
            if self._state != "SEARCHING":
                return None
            return self._search_budget_exhausted

    def is_budget_exhausted_error(self, exc: BaseException) -> bool:
        """Return True when ``exc`` is or wraps an explicit ``ModelBudgetExhaustedError``."""
        return any(
            isinstance(item, ModelBudgetExhaustedError) for item in _iter_exception_chain(exc)
        )

    def _is_budget_interception(self, exc: BaseException) -> bool:
        """Return True for a ``ModelRequestCancelled`` caused purely by search budget abort."""
        with self._lock:
            if (
                self._search_budget_exhausted is None
                or self._control.cancel_requested
                or self._fatal_error is not None
            ):
                return False
            return any(
                isinstance(item, ModelRequestCancelled)
                and item.request_id is not None
                and item.request_id in self._budget_interceptions
                for item in _iter_exception_chain(exc)
            )

    def _is_cancellation_exception(self, exc: BaseException) -> bool:
        with self._lock:
            return self._is_cancellation_exception_locked(exc)

    def _is_cancellation_exception_locked(self, exc: BaseException) -> bool:
        cancel_requested = self._control.cancel_requested
        interceptions = self._interceptions
        budget_interceptions = self._budget_interceptions
        for item in _iter_exception_chain(exc):
            if isinstance(item, ExecutionCancelled):
                return True
            if isinstance(item, ModelRequestCancelled):
                if cancel_requested:
                    return True
                if (
                    item.request_id is not None
                    and item.request_id in interceptions
                    and item.request_id not in budget_interceptions
                ):
                    return True
        return False

    @staticmethod
    def _classify_error_code(exc: Exception, phase: str) -> str:
        if phase == "VALIDATING" and isinstance(exc, (ValueError, TypeError)):
            return "VALIDATION"
        if _is_model_exception(exc):
            return "MODEL"
        if _is_delivery_exception(exc):
            return "DELIVERY"
        if isinstance(exc, (ValueError, TypeError)):
            return "POLICY"
        return "PROGRAM"

    def _elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._start_monotonic)

    def _make_event_locked(
        self,
        kind: str,
        payload: EventPayload,
        *,
        elapsed: float | None = None,
    ) -> OptimizationEvent:
        self._seq += 1
        return OptimizationEvent(
            schema_version=EVENT_SCHEMA_VERSION,
            run_id=self.run_id,
            seq=self._seq,
            mode=self._mode,
            state=self._state,
            elapsed_seconds=self._elapsed_seconds() if elapsed is None else elapsed,
            kind=kind,
            payload=payload,
        )

    def _build_progress_locked(self, elapsed: float) -> OptimizationProgress:
        search_progress: SearchProgress | None = None
        if self._mode in ("search", "run") and (
            self._state != "VALIDATING" or self._search_candidates or self._search_metric_calls is not None
        ):
            search_progress = SearchProgress(
                iteration=self._search_iteration,
                metric_calls=self._search_metric_calls,
                max_metric_calls=self._search_max_metric_calls,
                candidate_count=len(self._search_candidates),
                best_validation_mean=self._search_best_val,
                stop_reason=self._search_stop_reason,
            )
        eval_progress: EvaluationProgress | None = None
        if self._state == "EVALUATING" or self._completed_reports or self._eval_completed_rows > 0:
            prog_count = (
                self._eval_program_count
                if self._eval_program_count > 0
                else max(1, len(self._completed_reports))
            )
            eval_progress = EvaluationProgress(
                program_count=prog_count,
                completed_reports=len(self._completed_reports),
                active_candidate_id=self._active_candidate_id,
                completed_rows=self._eval_completed_rows,
                expected_rows=self._eval_expected_rows,
            )
        return OptimizationProgress(
            run_id=self.run_id,
            mode=self._mode,
            state=self._state,
            elapsed_seconds=elapsed,
            stop_search_requested=self._control.stop_requested,
            cancel_requested=self._control.cancel_requested,
            search=search_progress,
            evaluation=eval_progress,
            runtime_statistics=self._statistics_locked(),
        )

    def _make_progress_event_locked(self, *, immediate: bool) -> OptimizationEvent:
        now = time.monotonic()
        elapsed = max(0.0, now - self._start_monotonic)
        snapshot = self._build_progress_locked(elapsed)
        self._last_progress_time = now
        self._last_progress_snapshot = snapshot
        return self._make_event_locked("PROGRESS", snapshot, elapsed=elapsed)

    def _maybe_make_throttled_progress_locked(self) -> OptimizationEvent | None:
        now = time.monotonic()
        if (
            self._last_progress_time is not None
            and (now - self._last_progress_time) < _PROGRESS_THROTTLE_SECONDS
        ):
            return None
        elapsed = max(0.0, now - self._start_monotonic)
        snapshot = self._build_progress_locked(elapsed)
        if self._last_progress_snapshot is not None:
            prev = self._last_progress_snapshot
            if (
                prev.state == snapshot.state
                and prev.search == snapshot.search
                and prev.evaluation == snapshot.evaluation
                and prev.runtime_statistics == snapshot.runtime_statistics
                and prev.stop_search_requested == snapshot.stop_search_requested
                and prev.cancel_requested == snapshot.cancel_requested
            ):
                return None
        self._last_progress_time = now
        self._last_progress_snapshot = snapshot
        return self._make_event_locked("PROGRESS", snapshot, elapsed=elapsed)

    def _prepare_state_events(
        self,
        *,
        previous: str | None,
        new_state: str,
        error_code: str | None,
    ) -> list[OptimizationEvent]:
        state_event = self._make_event_locked(
            "STATE_CHANGED",
            StateChanged(previous=previous, error_code=error_code),
        )
        progress_event = self._make_progress_event_locked(immediate=True)
        return [state_event, progress_event]

    def _prepare_terminal_events_locked(
        self,
        *,
        previous: str,
        terminal_state: str,
        error_code: str | None,
    ) -> list[OptimizationEvent]:
        # Per lifecycle.mdx and progress.mdx: send final PROGRESS first, end with terminal STATE_CHANGED.
        progress_event = self._make_progress_event_locked(immediate=True)
        state_event = self._make_event_locked(
            "STATE_CHANGED",
            StateChanged(previous=previous, error_code=error_code),
        )
        return [progress_event, state_event]

    def _build_event_locked(
        self,
        stage: str,
        details: Mapping[str, Any],
    ) -> tuple[str, EventPayload, bool, bool]:
        key = stage.lower()
        if key == "candidate_validated" and "candidate_id" in details:
            cid = str(details["candidate_id"])
            val_mean = float(details.get("validation_mean", details.get("validation_score", 0.0)))
            iteration = int(details.get("iteration", self._search_iteration))
            parent_ids = tuple(str(p) for p in details.get("parent_ids", ()))
            evaluated = int(details.get("evaluated", 0))
            total = int(details.get("total", evaluated))
            self._search_iteration = max(self._search_iteration, iteration)
            self._search_candidates.add(cid)
            if self._search_best_val is None or val_mean > self._search_best_val:
                self._search_best_val = val_mean
            return (
                "CANDIDATE_VALIDATED",
                CandidateValidated(
                    iteration=iteration,
                    candidate_id=cid,
                    parent_ids=parent_ids,
                    validation_mean=val_mean,
                    evaluated=evaluated,
                    total=total,
                ),
                True,
                False,
            )

        if key == "iteration_finished" and {"iteration", "branch", "outcome"} <= details.keys():
            iteration = int(details["iteration"])
            self._search_iteration = max(self._search_iteration, iteration)
            metric_calls = details.get("metric_calls")
            if metric_calls is not None:
                self._search_metric_calls = int(metric_calls)
            return (
                "ITERATION_FINISHED",
                IterationFinished(
                    iteration=iteration,
                    branch=str(details["branch"]),
                    outcome=str(details["outcome"]),
                    parent_ids=tuple(str(p) for p in details.get("parent_ids", ())),
                    candidate_id=(
                        str(details["candidate_id"])
                        if details.get("candidate_id") is not None
                        else None
                    ),
                    reason_code=(
                        str(details["reason_code"])
                        if details.get("reason_code") is not None
                        else None
                    ),
                    minibatch_old_sum=(
                        float(details["old_score"])
                        if details.get("old_score") is not None
                        else None
                    ),
                    minibatch_new_sum=(
                        float(details["new_score"])
                        if details.get("new_score") is not None
                        else None
                    ),
                    metric_calls=int(metric_calls) if metric_calls is not None else None,
                ),
                False,
                True,
            )

        if key == "search_stopped" and "reason" in details:
            reason = str(details["reason"])
            metric_calls = int(details.get("metric_calls", 0))
            candidate_count = int(details.get("candidate_count", len(self._search_candidates)))
            self._search_stop_reason = reason
            self._search_metric_calls = metric_calls
            return (
                "SEARCH_STOPPED",
                SearchStopped(
                    reason=reason,
                    metric_calls=metric_calls,
                    candidate_count=candidate_count,
                ),
                False,
                False,
            )

        if key == "evaluation_finished" and {"candidate_id", "total_count"} <= details.keys():
            return (
                "EVALUATION_FINISHED",
                EvaluationFinished(
                    search_run_id=(
                        str(details["search_run_id"])
                        if details.get("search_run_id") is not None
                        else None
                    ),
                    candidate_id=str(details.get("candidate_id", "0")),
                    total_count=int(details.get("total_count", 0)),
                    valid_count=int(details.get("valid_count", 0)),
                    invalid_count=int(details.get("invalid_count", 0)),
                    mean_score=float(details.get("mean_score", 0.0)),
                ),
                True,
                False,
            )

        if key == "budget_updated":
            if details.get("metric_calls") is not None:
                self._search_metric_calls = int(details["metric_calls"])
            if details.get("iteration") is not None:
                self._search_iteration = max(self._search_iteration, int(details["iteration"]))
            return (
                "BUDGET_UPDATED",
                StageEvent(stage=stage, details=freeze_event_value(dict(details))),
                False,
                True,
            )

        return (
            stage.upper(),
            StageEvent(stage=stage, details=freeze_event_value(dict(details))),
            False,
            False,
        )

    def _deliver_events(self, events: list[OptimizationEvent]) -> None:
        handler = self._event_handler
        if handler is None or not events:
            return
        for event in events:
            try:
                handler(event)
            except Exception as exc:  # noqa: BLE001
                # Event/progress listener failures are strictly nonfatal; record only sanitized type.
                with self._lock:
                    self._event_errors.append(f"{event.kind}:{type(exc).__name__}")
