"""Gateway binding protocol, attempt records, and deduplicated usage accounting."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from dspy.clients.base_lm import BaseLM
from dspy.lm15 import Request, Response, Usage

__all__ = [
    "USAGE_FIELDS",
    "AttemptLedger",
    "AttemptRecord",
    "BoundGatewayEngine",
    "GatewayEngine",
    "ModelRequestCancelled",
    "ModelStatistics",
    "TokenCount",
    "bind_lm",
    "is_bindable_engine",
    "summarize_attempts",
]

ExecutionPhase = Literal["SEARCHING", "EVALUATING"]
ModelRole = Literal["task", "reflection"]
AttemptOutcome = Literal["ok", "error", "unknown"]

_VALID_PHASES = frozenset({"SEARCHING", "EVALUATING"})
_VALID_ROLES = frozenset({"task", "reflection"})
_VALID_OUTCOMES = frozenset({"ok", "error", "unknown"})

USAGE_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "input_audio_tokens",
    "output_audio_tokens",
)


def _require_nonblank(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string, got {value!r}")
    return value


def _validate_optional_str(name: str, value: Any) -> None:
    if value is not None and (type(value) is not str or not value.strip()):
        raise ValueError(f"{name} must be a nonblank string or None, got {value!r}")


class ModelRequestCancelled(Exception):
    """Raised by a bound gateway backend when an outbound request is aborted due to cancellation."""

    def __init__(
        self,
        request_id: str | None = None,
        message: str | None = None,
    ) -> None:
        if request_id is not None and (type(request_id) is not str or not request_id.strip()):
            raise ValueError(f"request_id must be a nonblank string or None, got {request_id!r}")
        self.request_id = request_id
        text = (
            message
            if message is not None
            else (
                f"model request cancelled: {request_id}"
                if request_id is not None
                else "model request cancelled"
            )
        )
        super().__init__(text)


@dataclass(frozen=True)
class AttemptRecord:
    """Per-attempt gateway metering record reported via ``on_attempt``."""

    run_id: str
    phase: ExecutionPhase
    role: ModelRole
    model: str
    request_id: str
    attempt_id: str
    attempt_no: int
    outcome: AttemptOutcome
    usage: Usage
    elapsed_seconds: float
    provider_request_id: str | None = None
    call_id: str | None = None
    candidate_id: str | None = None
    sample_id: str | None = None
    error_code: str | None = None

    def __post_init__(self) -> None:
        _require_nonblank("run_id", self.run_id)
        if self.phase not in _VALID_PHASES:
            raise ValueError(
                f"phase must be one of {sorted(_VALID_PHASES)}, got {self.phase!r}"
            )
        if self.role not in _VALID_ROLES:
            raise ValueError(
                f"role must be one of {sorted(_VALID_ROLES)}, got {self.role!r}"
            )
        _require_nonblank("model", self.model)
        _require_nonblank("request_id", self.request_id)
        _require_nonblank("attempt_id", self.attempt_id)
        if type(self.attempt_no) is not int or self.attempt_no < 1:
            raise ValueError(f"attempt_no must be an integer >= 1, got {self.attempt_no!r}")
        if self.outcome not in _VALID_OUTCOMES:
            raise ValueError(
                f"outcome must be one of {sorted(_VALID_OUTCOMES)}, got {self.outcome!r}"
            )
        if not isinstance(self.usage, Usage):
            raise TypeError(
                f"usage must be a dspy.lm15.Usage instance, got {type(self.usage).__name__}"
            )
        if (
            isinstance(self.elapsed_seconds, bool)
            or not isinstance(self.elapsed_seconds, (int, float))
            or not math.isfinite(float(self.elapsed_seconds))
            or float(self.elapsed_seconds) < 0.0
        ):
            raise ValueError(
                f"elapsed_seconds must be a finite non-negative float, got {self.elapsed_seconds!r}"
            )
        object.__setattr__(self, "elapsed_seconds", float(self.elapsed_seconds))
        _validate_optional_str("provider_request_id", self.provider_request_id)
        _validate_optional_str("call_id", self.call_id)
        _validate_optional_str("candidate_id", self.candidate_id)
        _validate_optional_str("sample_id", self.sample_id)
        _validate_optional_str("error_code", self.error_code)


@dataclass(frozen=True)
class TokenCount:
    """Aggregated token count preserving known sum and reporting coverage."""

    known_sum: int
    reported_count: int


@dataclass(frozen=True)
class ModelStatistics:
    """Per-(phase, role, model) deduplicated attempt and token summary."""

    lm_call_count: int | None
    attempt_count: int
    retry_count: int
    outcomes: Mapping[str, int]
    in_flight: int | None
    tokens: Mapping[str, TokenCount]
    queue_seconds: float | None
    attempt_seconds: float
    accounting_complete: bool


@runtime_checkable
class BoundGatewayEngine(Protocol):
    """Per-run DSPy engine interface returned by :meth:`GatewayEngine.bind`."""

    def complete(self, request: Request) -> Response: ...


@runtime_checkable
class GatewayEngine(Protocol):
    """Bindable gateway engine protocol implemented by production model backends."""

    def bind(
        self,
        *,
        run_id: str,
        phase: ExecutionPhase,
        role: ModelRole,
        candidate_id: str | None = None,
        cancelled: Callable[[], bool],
        on_cancel: Callable[[str], None],
        on_attempt: Callable[[AttemptRecord], None],
        on_failure: Callable[[Exception], None],
    ) -> BoundGatewayEngine: ...


def is_bindable_engine(engine: Any) -> bool:
    """Return True when ``engine`` exposes the gateway ``bind(...)`` interface."""
    return engine is not None and not isinstance(engine, str) and callable(
        getattr(engine, "bind", None)
    )


class AttemptLedger:
    """Thread-safe ledger deduplicating ``AttemptRecord`` entries by ``(run_id, attempt_id)``."""

    def __init__(self, *, run_id: str | None = None) -> None:
        if run_id is not None:
            _require_nonblank("run_id", run_id)
        self._run_id = run_id
        self._lock = threading.Lock()
        self._records: dict[tuple[str, str], AttemptRecord] = {}
        self._order: list[tuple[str, str]] = []
        self._conflicts: list[tuple[tuple[str, str], AttemptRecord]] = []
        self._accounting_complete = True

    def record(self, attempt: AttemptRecord) -> bool:
        """Record an attempt. Returns True if newly added, False on identical duplicate.

        Conflicting duplicates for an existing ``(run_id, attempt_id)`` never overwrite
        the original record; they mark accounting incomplete and raise ``ValueError``.
        """
        if not isinstance(attempt, AttemptRecord):
            raise TypeError(
                f"attempt must be an AttemptRecord, got {type(attempt).__name__}"
            )
        if self._run_id is not None and attempt.run_id != self._run_id:
            raise ValueError(
                f"attempt.run_id {attempt.run_id!r} does not match ledger run_id {self._run_id!r}"
            )
        key = (attempt.run_id, attempt.attempt_id)
        with self._lock:
            existing = self._records.get(key)
            if existing is not None:
                if existing == attempt:
                    return False
                self._conflicts.append((key, attempt))
                self._accounting_complete = False
                raise ValueError(
                    f"conflicting duplicate attempt record for run_id={attempt.run_id!r}, "
                    f"attempt_id={attempt.attempt_id!r}"
                )
            self._records[key] = attempt
            self._order.append(key)
            return True

    def mark_incomplete(self) -> None:
        with self._lock:
            self._accounting_complete = False

    @property
    def accounting_complete(self) -> bool:
        with self._lock:
            return self._accounting_complete

    @property
    def conflicts(self) -> tuple[tuple[tuple[str, str], AttemptRecord], ...]:
        with self._lock:
            return tuple(self._conflicts)

    def snapshot(self) -> tuple[AttemptRecord, ...]:
        with self._lock:
            return tuple(self._records[key] for key in self._order)

    def request_count(self, role: ModelRole) -> int:
        with self._lock:
            return len(
                {
                    self._records[key].request_id
                    for key in self._order
                    if self._records[key].role == role
                }
            )

    def summarize(self) -> Mapping[tuple[str, str, str], ModelStatistics]:
        with self._lock:
            items = tuple(self._records[key] for key in self._order)
            complete = self._accounting_complete
        return summarize_attempts(items, accounting_complete=complete)


def summarize_attempts(
    attempts: Iterable[AttemptRecord],
    *,
    accounting_complete: bool = True,
) -> Mapping[tuple[str, str, str], ModelStatistics]:
    """Deduplicate and aggregate attempts by ``(phase, role, model)``."""
    unique: dict[tuple[str, str], AttemptRecord] = {}
    order: list[tuple[str, str]] = []
    for item in attempts:
        if not isinstance(item, AttemptRecord):
            raise TypeError(f"expected AttemptRecord, got {type(item).__name__}")
        key = (item.run_id, item.attempt_id)
        existing = unique.get(key)
        if existing is not None:
            if existing != item:
                raise ValueError(
                    f"conflicting duplicate attempt record for run_id={item.run_id!r}, "
                    f"attempt_id={item.attempt_id!r}"
                )
            continue
        unique[key] = item
        order.append(key)

    grouped: dict[tuple[str, str, str], list[AttemptRecord]] = {}
    for key in order:
        rec = unique[key]
        group_key: tuple[str, str, str] = (rec.phase, rec.role, rec.model)
        grouped.setdefault(group_key, []).append(rec)

    result: dict[tuple[str, str, str], ModelStatistics] = {}
    for group_key, records in grouped.items():
        request_ids = {rec.request_id for rec in records}
        outcomes = {"ok": 0, "error": 0, "unknown": 0}
        retry_count = 0
        attempt_seconds = 0.0
        for rec in records:
            outcomes[rec.outcome] += 1
            if rec.attempt_no > 1:
                retry_count += 1
            attempt_seconds += rec.elapsed_seconds

        tokens: dict[str, TokenCount] = {}
        for field_name in USAGE_FIELDS:
            known_sum = 0
            reported = 0
            for rec in records:
                val = getattr(rec.usage, field_name, None)
                if val is not None:
                    known_sum += val
                    reported += 1
            tokens[field_name] = TokenCount(known_sum=known_sum, reported_count=reported)

        result[group_key] = ModelStatistics(
            lm_call_count=len(request_ids),
            attempt_count=len(records),
            retry_count=retry_count,
            outcomes=MappingProxyType(outcomes),
            in_flight=None,
            tokens=MappingProxyType(tokens),
            queue_seconds=None,
            attempt_seconds=attempt_seconds,
            accounting_complete=accounting_complete,
        )

    return MappingProxyType(result)


def bind_lm(
    template: BaseLM,
    context: Any,
    *,
    phase: ExecutionPhase,
    role: ModelRole,
    candidate_id: str | None = None,
) -> BaseLM:
    """Bind a gateway-backed template LM to ``context`` without mutating ``template``."""
    if not isinstance(template, BaseLM):
        raise TypeError(f"template must be a dspy.BaseLM, got {type(template).__name__}")
    engine = template.engine
    if not is_bindable_engine(engine):
        raise TypeError(
            "template.engine does not implement the gateway bind(...) interface"
        )
    scope = context.scope(phase, role, candidate_id)
    backend = engine.bind(
        run_id=context.run_id,
        phase=phase,
        role=role,
        candidate_id=candidate_id,
        cancelled=scope.should_abort,
        on_cancel=scope.record_interception,
        on_attempt=scope.record_attempt,
        on_failure=scope.record_failure,
    )
    if not callable(getattr(backend, "complete", None)):
        raise TypeError("gateway bind(...) must return an engine implementing complete(Request)")
    return BaseLM.copy(template, engine=backend, cache=False, num_retries=0)
