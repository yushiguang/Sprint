"""Host-injected ModelGateway port, capability preflight, metering, and DSPy bridge."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from dspy.clients.base_lm import BaseLM

from ._contracts import _MODEL_FIELDS, InferenceSpec
from ._gateway_bridge import (
    _BoundHostGatewayEngine,
    _BridgeTypes,
    _build_lm_kwargs,
    _HostGatewayEngine,
    bind_lm,
    is_bindable_engine,
)
from ._gateway_bridge import _from_dspy_usage as _bridge_from_dspy_usage
from ._gateway_bridge import _to_dspy_usage as _bridge_to_dspy_usage

__all__ = [
    "USAGE_FIELDS",
    "AttemptLedger",
    "AttemptRecord",
    "ChatMessage",
    "ImageContent",
    "ModelBudgetExhaustedError",
    "ModelCapabilities",
    "ModelGateway",
    "ModelGatewayError",
    "ModelRequest",
    "ModelRequestCancelled",
    "ModelResponse",
    "ModelStatistics",
    "NumericRange",
    "TextContent",
    "TokenCount",
    "TokenUsage",
    "bind_lm",
    "compute_model_fingerprint",
    "create_template_lm",
    "is_bindable_engine",
    "summarize_attempts",
    "validate_inference",
]

ExecutionPhase = Literal["SEARCHING", "EVALUATING"]
ModelRole = Literal["task", "reflection"]
AttemptOutcome = Literal["ok", "error", "unknown"]
ChatRole = Literal["system", "developer", "user", "assistant"]
ImageDetail = Literal["low", "high", "auto"]
ResponseFormatMode = Literal["text", "json"]

_VALID_PHASES = frozenset({"SEARCHING", "EVALUATING"})
_VALID_ROLES = frozenset({"task", "reflection"})
_VALID_OUTCOMES = frozenset({"ok", "error", "unknown"})
_VALID_CHAT_ROLES = frozenset({"system", "developer", "user", "assistant"})
_VALID_IMAGE_DETAILS = frozenset({"low", "high", "auto"})
_VALID_RESPONSE_FORMATS = frozenset({"text", "json"})
_VALID_PARAM_KEYS = frozenset(_MODEL_FIELDS)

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


def _validate_http_status(value: Any) -> None:
    if value is not None and (type(value) is not int or not (100 <= value <= 599)):
        raise ValueError(
            f"http_status must be an HTTP status int in [100, 599] or None, got {value!r}"
        )


def _validate_nonneg_float(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    return float(value)


def _validate_attempt_count(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"attempt_count must be an integer >= 1, got {value!r}")
    return value


_call_ids: ContextVar[tuple[str | None, str | None]] = ContextVar(
    "sprint_model_call_ids", default=(None, None)
)


@contextmanager
def _model_call_scope(
    *, sample_id: str | None, candidate_id: str | None = None,
) -> Iterator[None]:
    """Scope task attribution to a worker, restoring nested calls even on failure."""
    _validate_optional_str("sample_id", sample_id)
    _validate_optional_str("candidate_id", candidate_id)
    token = _call_ids.set((sample_id, candidate_id))
    try:
        yield
    finally:
        _call_ids.reset(token)


@dataclass(frozen=True)
class NumericRange:
    """Inclusive numeric bounds declared by a host gateway for an inference parameter."""

    min: float | None = None
    max: float | None = None

    def __post_init__(self) -> None:
        lo: float | None = None
        hi: float | None = None
        if self.min is not None:
            if type(self.min) not in (int, float) or not math.isfinite(float(self.min)):
                raise ValueError(f"min must be a finite number or None, got {self.min!r}")
            lo = float(self.min)
            object.__setattr__(self, "min", lo)
        if self.max is not None:
            if type(self.max) not in (int, float) or not math.isfinite(float(self.max)):
                raise ValueError(f"max must be a finite number or None, got {self.max!r}")
            hi = float(self.max)
            object.__setattr__(self, "max", hi)
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"NumericRange min ({lo}) must be <= max ({hi})")


@dataclass(frozen=True)
class ModelCapabilities:
    """Pure-data capability description returned by ``ModelGateway.describe(model_id)``."""

    model_id: str
    supports_response_schema: bool = True
    revision: str | None = None
    param_specs: Mapping[str, NumericRange | frozenset[str] | None] | None = None

    def __post_init__(self) -> None:
        _require_nonblank("model_id", self.model_id)
        if type(self.supports_response_schema) is not bool:
            raise TypeError(
                "supports_response_schema must be a bool, "
                f"got {type(self.supports_response_schema).__name__}"
            )
        _validate_optional_str("revision", self.revision)
        if self.param_specs is not None:
            if not isinstance(self.param_specs, Mapping):
                raise TypeError(
                    f"param_specs must be a mapping or None, got {type(self.param_specs).__name__}"
                )
            frozen: dict[str, NumericRange | frozenset[str] | None] = {}
            for key, spec in self.param_specs.items():
                if type(key) is not str or key not in _VALID_PARAM_KEYS:
                    raise ValueError(f"unknown InferenceSpec parameter in param_specs: {key!r}")
                if spec is None or isinstance(spec, NumericRange):
                    frozen[key] = spec
                elif isinstance(spec, frozenset):
                    if not spec or any(type(v) is not str or not v.strip() for v in spec):
                        raise ValueError(
                            f"param_specs[{key!r}] frozenset must contain nonblank strings"
                        )
                    frozen[key] = spec
                else:
                    raise TypeError(
                        f"param_specs[{key!r}] must be NumericRange, frozenset[str], or None; "
                        f"got {type(spec).__name__}"
                    )
            object.__setattr__(self, "param_specs", MappingProxyType(frozen))


@dataclass(frozen=True)
class TextContent:
    """Plain text content part inside a ``ChatMessage``."""

    text: str

    def __post_init__(self) -> None:
        if type(self.text) is not str:
            raise TypeError(f"text must be a str, got {type(self.text).__name__}")


@dataclass(frozen=True)
class ImageContent:
    """Image content part inside a ``ChatMessage`` (exactly one of ``url`` or ``data``)."""

    url: str | None = None
    data: bytes | None = None
    media_type: str = "image/png"
    detail: ImageDetail | None = None

    def __post_init__(self) -> None:
        has_url = self.url is not None
        has_data = self.data is not None
        if has_url == has_data:
            raise ValueError("ImageContent requires exactly one of 'url' or 'data'")
        if has_url:
            _require_nonblank("url", self.url)
        if has_data and (not isinstance(self.data, bytes) or not self.data):
            raise ValueError("ImageContent.data must be non-empty bytes")
        _require_nonblank("media_type", self.media_type)
        if self.detail is not None and self.detail not in _VALID_IMAGE_DETAILS:
            raise ValueError(
                f"detail must be one of {sorted(_VALID_IMAGE_DETAILS)} or None, got {self.detail!r}"
            )


@dataclass(frozen=True)
class ChatMessage:
    """Provider-agnostic chat message passed to ``ModelGateway.complete``."""

    role: ChatRole
    content: str | tuple[TextContent | ImageContent, ...]

    def __post_init__(self) -> None:
        if self.role not in _VALID_CHAT_ROLES:
            raise ValueError(
                f"role must be one of {sorted(_VALID_CHAT_ROLES)}, got {self.role!r}"
            )
        if type(self.content) is str:
            return
        if not isinstance(self.content, tuple) or any(
            not isinstance(part, (TextContent, ImageContent)) for part in self.content
        ):
            raise TypeError(
                "content must be a str or tuple of TextContent | ImageContent"
            )


@dataclass(frozen=True)
class TokenUsage:
    """Canonical provider-agnostic token usage (parts-of semantics matching lm15)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    input_audio_tokens: int | None = None
    output_audio_tokens: int | None = None

    def __post_init__(self) -> None:
        for field_name in USAGE_FIELDS:
            val = getattr(self, field_name)
            if val is not None and (type(val) is not int or val < 0):
                raise ValueError(
                    f"{field_name} must be a non-negative integer or None, got {val!r}"
                )
        if self.input_tokens is not None:
            for part_name in ("cache_read_tokens", "cache_write_tokens", "input_audio_tokens"):
                part_val = getattr(self, part_name)
                if part_val is not None and part_val > self.input_tokens:
                    raise ValueError(
                        f"{part_name} ({part_val}) cannot exceed input_tokens ({self.input_tokens})"
                    )
        if self.output_tokens is not None:
            for part_name in ("reasoning_tokens", "output_audio_tokens"):
                part_val = getattr(self, part_name)
                if part_val is not None and part_val > self.output_tokens:
                    raise ValueError(
                        f"{part_name} ({part_val}) cannot exceed output_tokens "
                        f"({self.output_tokens})"
                    )
        if self.input_tokens is not None and self.output_tokens is not None:
            expected_total = self.input_tokens + self.output_tokens
            if self.total_tokens is None:
                object.__setattr__(self, "total_tokens", expected_total)
            elif self.total_tokens != expected_total:
                raise ValueError(
                    f"total_tokens ({self.total_tokens}) must equal "
                    f"input_tokens + output_tokens ({expected_total})"
                )
        elif self.total_tokens is not None:
            if self.input_tokens is not None and self.input_tokens > self.total_tokens:
                raise ValueError(
                    f"input_tokens ({self.input_tokens}) cannot exceed "
                    f"total_tokens ({self.total_tokens})"
                )
            if self.output_tokens is not None and self.output_tokens > self.total_tokens:
                raise ValueError(
                    f"output_tokens ({self.output_tokens}) cannot exceed "
                    f"total_tokens ({self.total_tokens})"
                )


def _to_dspy_usage(usage: TokenUsage | None) -> Any:
    return _bridge_to_dspy_usage(usage, USAGE_FIELDS)


def _from_dspy_usage(usage: Any) -> TokenUsage:
    return _bridge_from_dspy_usage(usage, TokenUsage, USAGE_FIELDS)


@dataclass(frozen=True)
class ModelRequest:
    """Thread-safe model invocation request sent to ``ModelGateway.complete``.

    When ``response_format == "json"``, the host adapter SHOULD strip outer markdown
    code fences if its provider emits them, pass ``response_schema`` when present,
    and return genuinely non-JSON text verbatim so it scores as ``FORMAT_ERROR``.
    """

    model_id: str
    messages: tuple[ChatMessage, ...]
    inference: InferenceSpec = field(default_factory=InferenceSpec)
    response_format: ResponseFormatMode = "text"
    response_schema: Mapping[str, Any] | None = None
    run_id: str | None = None
    request_id: str | None = None
    phase: ExecutionPhase | None = None
    role: ModelRole | None = None
    candidate_id: str | None = None
    sample_id: str | None = None
    cancelled: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        _require_nonblank("model_id", self.model_id)
        if not isinstance(self.messages, tuple) or not self.messages or any(
            not isinstance(m, ChatMessage) for m in self.messages
        ):
            raise ValueError("messages must be a non-empty tuple of ChatMessage")
        if not isinstance(self.inference, InferenceSpec):
            raise TypeError(
                f"inference must be an InferenceSpec, got {type(self.inference).__name__}"
            )
        if self.response_format not in _VALID_RESPONSE_FORMATS:
            raise ValueError(
                f"response_format must be 'text' or 'json', got {self.response_format!r}"
            )
        if self.response_schema is not None and not isinstance(self.response_schema, Mapping):
            raise TypeError(
                "response_schema must be a mapping or None, "
                f"got {type(self.response_schema).__name__}"
            )
        _validate_optional_str("run_id", self.run_id)
        _validate_optional_str("request_id", self.request_id)
        if self.phase is not None and self.phase not in _VALID_PHASES:
            raise ValueError(
                f"phase must be one of {sorted(_VALID_PHASES)} or None, got {self.phase!r}"
            )
        if self.role is not None and self.role not in _VALID_ROLES:
            raise ValueError(
                f"role must be one of {sorted(_VALID_ROLES)} or None, got {self.role!r}"
            )
        _validate_optional_str("candidate_id", self.candidate_id)
        _validate_optional_str("sample_id", self.sample_id)
        if self.cancelled is not None and not callable(self.cancelled):
            raise TypeError("cancelled must be callable or None")


@dataclass(frozen=True)
class ModelResponse:
    """Result returned by ``ModelGateway.complete``.

    ``text`` is intentionally plain ``str`` and never JSON-validated here so malformed
    model outputs degrade to ``PredictionStatus.FORMAT_ERROR`` instead of aborting runs.
    """

    text: str
    usage: TokenUsage | None = None
    provider_request_id: str | None = None
    response_model: str | None = None
    http_status: int | None = None
    attempt_count: int = 1
    elapsed_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.text) is not str:
            raise TypeError(f"text must be a str, got {type(self.text).__name__}")
        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise TypeError(
                f"usage must be a TokenUsage or None, got {type(self.usage).__name__}"
            )
        _validate_optional_str("provider_request_id", self.provider_request_id)
        _validate_optional_str("response_model", self.response_model)
        _validate_http_status(self.http_status)
        _validate_attempt_count(self.attempt_count)
        if self.elapsed_seconds is not None:
            object.__setattr__(
                self,
                "elapsed_seconds",
                _validate_nonneg_float("elapsed_seconds", self.elapsed_seconds),
            )


class ModelGatewayError(Exception):
    """Infrastructure/provider error raised by a host ``ModelGateway.complete`` implementation."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        http_status: int | None = None,
        provider_request_id: str | None = None,
        usage: TokenUsage | None = None,
        attempt_count: int = 1,
        elapsed_seconds: float | None = None,
    ) -> None:
        _validate_optional_str("error_code", error_code)
        _validate_http_status(http_status)
        _validate_optional_str("provider_request_id", provider_request_id)
        if usage is not None and not isinstance(usage, TokenUsage):
            raise TypeError(f"usage must be a TokenUsage or None, got {type(usage).__name__}")
        _validate_attempt_count(attempt_count)
        elapsed = (
            _validate_nonneg_float("elapsed_seconds", elapsed_seconds)
            if elapsed_seconds is not None
            else None
        )
        self.error_code = error_code
        self.http_status = http_status
        self.provider_request_id = provider_request_id
        self.usage = usage
        self.attempt_count = attempt_count
        self.elapsed_seconds = elapsed
        super().__init__(message)


class ModelBudgetExhaustedError(ModelGatewayError):
    """Explicit fail-closed signal that a host gateway's token/cost/quota budget is exhausted."""


class ModelRequestCancelled(Exception):
    """Raised when an outbound request is aborted due to cooperative cancellation."""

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


@runtime_checkable
class ModelGateway(Protocol):
    """Host-implemented, thread-safe model gateway port injected into ``SprintEngine``."""

    def describe(self, model_id: str) -> ModelCapabilities: ...

    def complete(self, request: ModelRequest) -> ModelResponse: ...


def validate_inference(
    capabilities: ModelCapabilities,
    inference: InferenceSpec,
) -> tuple[str, ...]:
    """Validate every non-None ``InferenceSpec`` field against ``capabilities.param_specs``."""
    if not isinstance(capabilities, ModelCapabilities):
        return (f"expected ModelCapabilities, got {type(capabilities).__name__}",)
    if not isinstance(inference, InferenceSpec):
        return (f"expected InferenceSpec, got {type(inference).__name__}",)
    if capabilities.param_specs is None:
        return ()

    errors: list[str] = []
    canonical = inference._canonical_dict()
    for name, value in canonical.items():
        if name not in capabilities.param_specs:
            errors.append(
                f"unsupported inference parameter {name!r} for model {capabilities.model_id!r}"
            )
            continue
        spec = capabilities.param_specs[name]
        if spec is None:
            continue
        if isinstance(spec, NumericRange):
            if type(value) not in (int, float):
                errors.append(
                    f"inference parameter {name!r} value {value!r} is not numeric "
                    f"for model {capabilities.model_id!r}"
                )
                continue
            if spec.min is not None and value < spec.min:
                errors.append(
                    f"inference parameter {name!r}={value!r} is below minimum {spec.min} "
                    f"for model {capabilities.model_id!r}"
                )
            if spec.max is not None and value > spec.max:
                errors.append(
                    f"inference parameter {name!r}={value!r} exceeds maximum {spec.max} "
                    f"for model {capabilities.model_id!r}"
                )
        elif isinstance(spec, frozenset):
            if name == "stop":
                invalid = [item for item in value if item not in spec]
                if invalid:
                    errors.append(
                        f"inference parameter 'stop' contains unsupported values {invalid!r} "
                        f"for model {capabilities.model_id!r}"
                    )
            else:
                raw_value = getattr(inference, name)
                if value not in spec and raw_value not in spec:
                    errors.append(
                        f"inference parameter {name!r}={raw_value!r} is not in allowed set "
                        f"{sorted(spec)!r} for model {capabilities.model_id!r}"
                    )
    return tuple(errors)


def compute_model_fingerprint(
    model_id: str,
    capabilities: ModelCapabilities,
    inference: InferenceSpec,
) -> str:
    """Compute canonical SHA-256 fingerprint over model identity, capabilities, and inference."""
    _require_nonblank("model_id", model_id)
    if not isinstance(capabilities, ModelCapabilities):
        raise TypeError(
            f"capabilities must be a ModelCapabilities, got {type(capabilities).__name__}"
        )
    if not isinstance(inference, InferenceSpec):
        raise TypeError(f"inference must be an InferenceSpec, got {type(inference).__name__}")
    payload = {
        "model_id": model_id,
        "revision": capabilities.revision,
        "supports_response_schema": capabilities.supports_response_schema,
        "inference": inference._canonical_dict(),
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AttemptRecord:
    """Logical gateway request metering record reported via ``on_attempt`` (no raw prompts)."""

    run_id: str
    phase: ExecutionPhase
    role: ModelRole
    model: str
    request_id: str
    attempt_id: str
    attempt_no: int
    outcome: AttemptOutcome
    usage: TokenUsage
    elapsed_seconds: float
    provider_request_id: str | None = None
    call_id: str | None = None
    candidate_id: str | None = None
    sample_id: str | None = None
    error_code: str | None = None
    http_status: int | None = None
    model_id: str | None = None
    response_model: str | None = None
    attempt_count: int = 1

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
        _validate_attempt_count(self.attempt_no)
        _validate_attempt_count(self.attempt_count)
        if self.outcome not in _VALID_OUTCOMES:
            raise ValueError(
                f"outcome must be one of {sorted(_VALID_OUTCOMES)}, got {self.outcome!r}"
            )
        if not isinstance(self.usage, TokenUsage):
            raise TypeError(
                f"usage must be a TokenUsage instance, got {type(self.usage).__name__}"
            )
        object.__setattr__(
            self,
            "elapsed_seconds",
            _validate_nonneg_float("elapsed_seconds", self.elapsed_seconds),
        )
        _validate_optional_str("provider_request_id", self.provider_request_id)
        _validate_optional_str("call_id", self.call_id)
        _validate_optional_str("candidate_id", self.candidate_id)
        _validate_optional_str("sample_id", self.sample_id)
        _validate_optional_str("error_code", self.error_code)
        _validate_http_status(self.http_status)
        _validate_optional_str("model_id", self.model_id)
        _validate_optional_str("response_model", self.response_model)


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
        """Record an attempt. Returns True if newly added, False on identical duplicate."""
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
                    (record.run_id, record.request_id)
                    for record in self._records.values()
                    if record.role == role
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
        request_ids = {(rec.run_id, rec.request_id) for rec in records}
        outcomes = {"ok": 0, "error": 0, "unknown": 0}
        attempt_count = 0
        retry_count = 0
        attempt_seconds = 0.0
        for rec in records:
            outcomes[rec.outcome] += 1
            attempt_count += rec.attempt_count
            retry_count += max(0, rec.attempt_count - 1)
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
            attempt_count=attempt_count,
            retry_count=retry_count,
            outcomes=MappingProxyType(outcomes),
            in_flight=None,
            tokens=MappingProxyType(tokens),
            queue_seconds=None,
            attempt_seconds=attempt_seconds,
            accounting_complete=accounting_complete,
        )

    return MappingProxyType(result)


# ---------------------------------------------------------------------------
# Internal thin DSPy BaseLM <-> ModelGateway bridge wiring
# ---------------------------------------------------------------------------

_BRIDGE_TYPES = _BridgeTypes(
    usage_fields=USAGE_FIELDS,
    call_ids=_call_ids,
    text_content=TextContent,
    image_content=ImageContent,
    chat_message=ChatMessage,
    token_usage=TokenUsage,
    model_request=ModelRequest,
    model_response=ModelResponse,
    model_gateway_error=ModelGatewayError,
    model_budget_exhausted_error=ModelBudgetExhaustedError,
    model_request_cancelled=ModelRequestCancelled,
    attempt_record=AttemptRecord,
)


def create_template_lm(
    gateway: ModelGateway,
    model_id: str,
    inference: InferenceSpec | None = None,
    *,
    capabilities: ModelCapabilities | None = None,
    role: ModelRole = "task",
) -> BaseLM:
    """Construct an unbound bindable ``BaseLM`` template backed by ``gateway`` (zero inference)."""
    if not isinstance(gateway, ModelGateway):
        raise TypeError(f"gateway must implement ModelGateway, got {type(gateway).__name__}")
    _require_nonblank("model_id", model_id)
    resolved_inference = InferenceSpec() if inference is None else inference
    if not isinstance(resolved_inference, InferenceSpec):
        raise TypeError(
            f"inference must be an InferenceSpec, got {type(resolved_inference).__name__}"
        )
    if role not in _VALID_ROLES:
        raise ValueError(f"role must be one of {sorted(_VALID_ROLES)}, got {role!r}")
    caps = gateway.describe(model_id) if capabilities is None else capabilities
    if not isinstance(caps, ModelCapabilities):
        raise TypeError(
            f"describe() must return ModelCapabilities, got {type(caps).__name__}"
        )
    errors = validate_inference(caps, resolved_inference)
    if errors:
        raise ValueError("; ".join(errors))
    engine = _HostGatewayEngine(
        gateway,
        model_id,
        resolved_inference,
        caps,
        _BRIDGE_TYPES,
        role=role,
    )
    return BaseLM(
        model_id,
        model_type="chat",
        engine=engine,
        cache=False,
        num_retries=0,
        **_build_lm_kwargs(resolved_inference),
    )


_ = (_BoundHostGatewayEngine, bind_lm, is_bindable_engine)
