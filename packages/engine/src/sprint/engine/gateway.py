"""Gateway configuration, built-in ModelGateway, attempt records, and usage accounting."""

from __future__ import annotations

import math
import threading
import urllib.parse
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from dspy.clients.base_lm import BaseLM
from dspy.lm15 import Request, Response, Usage

from ._contracts import ModelProfile
from ._lm15_gateway import (
    _PROTOCOL_PARAMS,
    InterceptedExchange,
    InterceptingTransport,
    _check_request,
    build_lm_kwargs_from_profile,
    build_provider_lm,
    default_sync_transport,
    execute_with_retry,
    sanitize_headers,
    sanitize_url,
)

__all__ = [
    "USAGE_FIELDS",
    "AttemptLedger",
    "AttemptRecord",
    "AuthHeaderMode",
    "BoundGatewayEngine",
    "EndpointConfig",
    "EndpointProtocol",
    "GatewayConfig",
    "GatewayEngine",
    "ModelCallExchange",
    "ModelGateway",
    "ModelRequestCancelled",
    "ModelStatistics",
    "PathMode",
    "TokenCount",
    "bind_lm",
    "is_bindable_engine",
    "sanitize_headers",
    "summarize_attempts",
]

ExecutionPhase = Literal["SEARCHING", "EVALUATING"]
ModelRole = Literal["task", "reflection"]
AttemptOutcome = Literal["ok", "error", "unknown"]
EndpointProtocol = Literal["openai-chat", "openai-responses", "azure-openai"]
PathMode = Literal["direct", "azure-deployment"]
AuthHeaderMode = Literal["bearer", "api-key"]

_VALID_PHASES = frozenset({"SEARCHING", "EVALUATING"})
_VALID_ROLES = frozenset({"task", "reflection"})
_VALID_OUTCOMES = frozenset({"ok", "error", "unknown"})
_VALID_PROTOCOLS = frozenset(_PROTOCOL_PARAMS)
_VALID_PATH_MODES = frozenset({"direct", "azure-deployment"})
_VALID_AUTH_HEADERS = frozenset({"bearer", "api-key"})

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
        raise ValueError(f"http_status must be an HTTP status int in [100, 599] or None, got {value!r}")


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
class EndpointConfig:
    """Runtime-only endpoint routing and credential config (never persisted in TaskStorage)."""

    protocol: EndpointProtocol
    base_url: str
    api_key: str | Callable[[], str] | None = field(default=None, repr=False)
    path_mode: PathMode = "direct"
    api_version: str | None = None
    auth_header: AuthHeaderMode = "bearer"
    default_headers: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}),
        repr=False,
    )
    timeout: float = 60.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        if self.protocol not in _VALID_PROTOCOLS:
            raise ValueError(
                f"protocol must be one of {sorted(_VALID_PROTOCOLS)}, got {self.protocol!r}"
            )
        _require_nonblank("base_url", self.base_url)
        parsed = urllib.parse.urlsplit(self.base_url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be a valid http:// or https:// URL")
        # lm15 appends its resource path to the base before we rewrite Azure routes.
        if "?" in self.base_url or "#" in self.base_url:
            raise ValueError("base_url cannot contain a query or fragment; use api_version")
        object.__setattr__(self, "base_url", self.base_url.strip().rstrip("/"))

        if (
            self.api_key is not None
            and not callable(self.api_key)
            and (type(self.api_key) is not str or not self.api_key.strip())
        ):
            raise ValueError("api_key must be a nonblank string, callable, or None")

        if self.path_mode not in _VALID_PATH_MODES:
            raise ValueError(
                f"path_mode must be one of {sorted(_VALID_PATH_MODES)}, got {self.path_mode!r}"
            )
        _validate_optional_str("api_version", self.api_version)
        if self.auth_header not in _VALID_AUTH_HEADERS:
            raise ValueError(
                f"auth_header must be one of {sorted(_VALID_AUTH_HEADERS)}, got {self.auth_header!r}"
            )

        if not isinstance(self.default_headers, Mapping):
            raise TypeError("default_headers must be a mapping")
        frozen_headers: dict[str, str] = {}
        for k, v in self.default_headers.items():
            if type(k) is not str or not k.strip():
                raise ValueError("default_headers keys must be nonblank strings")
            if type(v) is not str:
                raise TypeError("default_headers values must be strings")
            frozen_headers[k] = v
        object.__setattr__(self, "default_headers", MappingProxyType(frozen_headers))

        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(float(self.timeout))
            or float(self.timeout) <= 0.0
        ):
            raise ValueError(f"timeout must be a finite positive float, got {self.timeout!r}")
        object.__setattr__(self, "timeout", float(self.timeout))

        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative integer, got {self.max_retries!r}")


@dataclass(frozen=True)
class GatewayConfig:
    """Runtime gateway routing configuration injected into ``SprintEngine`` / ``ModelGateway``."""

    endpoints: Mapping[str, EndpointConfig] = field(
        default_factory=lambda: MappingProxyType({}),
        repr=False,
    )
    endpoint_resolver: Callable[[str], EndpointConfig] | None = None
    transport: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.endpoints, Mapping):
            raise TypeError("endpoints must be a mapping")
        frozen: dict[str, EndpointConfig] = {}
        for key, value in self.endpoints.items():
            _require_nonblank("endpoint_id", key)
            if not isinstance(value, EndpointConfig):
                raise TypeError(
                    f"endpoints[{key!r}] must be an EndpointConfig, got {type(value).__name__}"
                )
            frozen[key] = value
        object.__setattr__(self, "endpoints", MappingProxyType(frozen))

        if self.endpoint_resolver is not None and not callable(self.endpoint_resolver):
            raise TypeError("endpoint_resolver must be callable or None")

    def resolve_endpoint(self, endpoint_id: str) -> EndpointConfig:
        """Resolve an ``endpoint_id`` from static ``endpoints`` or dynamic ``endpoint_resolver``."""
        _require_nonblank("endpoint_id", endpoint_id)
        if endpoint_id in self.endpoints:
            return self.endpoints[endpoint_id]
        if self.endpoint_resolver is not None:
            resolved = self.endpoint_resolver(endpoint_id)
            if not isinstance(resolved, EndpointConfig):
                raise TypeError(
                    f"endpoint_resolver({endpoint_id!r}) must return EndpointConfig, "
                    f"got {type(resolved).__name__}"
                )
            return resolved
        raise KeyError(f"endpoint_id {endpoint_id!r} is not configured in GatewayConfig")


@dataclass(frozen=True)
class ModelCallExchange:
    """Sanitized full HTTP exchange record emitted to an optional ``trace_sink``."""

    run_id: str
    phase: ExecutionPhase
    role: ModelRole
    endpoint_id: str
    model: str
    request_id: str
    attempt_id: str
    attempt_no: int
    method: str
    url: str
    request_headers: Mapping[str, str]
    request_body: str
    response_status: int | None
    response_headers: Mapping[str, str]
    response_body: str | None
    usage: Usage
    elapsed_seconds: float
    outcome: AttemptOutcome
    provider_request_id: str | None = None
    model_profile_id: str | None = None
    candidate_id: str | None = None
    sample_id: str | None = None
    error_code: str | None = None
    response_model: str | None = None

    def __post_init__(self) -> None:
        _require_nonblank("run_id", self.run_id)
        if self.phase not in _VALID_PHASES:
            raise ValueError(f"phase must be one of {sorted(_VALID_PHASES)}, got {self.phase!r}")
        if self.role not in _VALID_ROLES:
            raise ValueError(f"role must be one of {sorted(_VALID_ROLES)}, got {self.role!r}")
        _require_nonblank("endpoint_id", self.endpoint_id)
        _require_nonblank("model", self.model)
        _require_nonblank("request_id", self.request_id)
        _require_nonblank("attempt_id", self.attempt_id)
        if type(self.attempt_no) is not int or self.attempt_no < 1:
            raise ValueError(f"attempt_no must be an integer >= 1, got {self.attempt_no!r}")
        _validate_http_status(self.response_status)
        if not isinstance(self.usage, Usage):
            raise TypeError(f"usage must be a dspy.lm15.Usage instance, got {type(self.usage).__name__}")
        if self.outcome not in _VALID_OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(_VALID_OUTCOMES)}, got {self.outcome!r}")
        object.__setattr__(self, "url", sanitize_url(self.url))
        object.__setattr__(self, "request_headers", sanitize_headers(self.request_headers))
        object.__setattr__(self, "response_headers", sanitize_headers(self.response_headers))
        _validate_optional_str("provider_request_id", self.provider_request_id)
        _validate_optional_str("model_profile_id", self.model_profile_id)
        _validate_optional_str("candidate_id", self.candidate_id)
        _validate_optional_str("sample_id", self.sample_id)
        _validate_optional_str("error_code", self.error_code)
        _validate_optional_str("response_model", self.response_model)


@dataclass(frozen=True)
class AttemptRecord:
    """Per-attempt gateway metering record reported via ``on_attempt`` (no raw prompts)."""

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
    http_status: int | None = None
    model_profile_id: str | None = None
    response_model: str | None = None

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
        _validate_http_status(self.http_status)
        _validate_optional_str("model_profile_id", self.model_profile_id)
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


class _LM15BoundEngine:
    """Per-run bound engine executing through ``dspy.lm15`` with metering and sanitized tracing."""

    supports_response_schema = True
    supports_reasoning = True
    _metered_transport = True

    def __init__(
        self,
        *,
        gateway: ModelGateway,
        profile: ModelProfile,
        endpoint: EndpointConfig,
        run_id: str,
        phase: ExecutionPhase,
        role: ModelRole,
        candidate_id: str | None,
        cancelled: Callable[[], bool],
        on_cancel: Callable[[str], None],
        on_attempt: Callable[[AttemptRecord], None],
        on_failure: Callable[[Exception], None],
        on_exchange: Callable[[ModelCallExchange], None] | None,
    ) -> None:
        self._gateway = gateway
        self._profile = profile
        self._run_id = run_id
        self._phase = phase
        self._role = role
        self._candidate_id = candidate_id
        self._cancelled = cancelled
        self._on_cancel = on_cancel
        self._on_attempt = on_attempt
        self._on_failure = on_failure
        self._on_exchange = on_exchange
        self._init_lock = threading.Lock()
        self._provider_lm: Any = None
        self._transport: InterceptingTransport | None = None
        self._endpoint = endpoint
        self.supported_params = _PROTOCOL_PARAMS[endpoint.protocol]

    def _ensure_client(self) -> tuple[EndpointConfig, Any, InterceptingTransport]:
        with self._init_lock:
            if self._provider_lm is not None and self._transport is not None:
                return self._endpoint, self._provider_lm, self._transport
            endpoint = self._endpoint
            raw_transport = (
                self._gateway.config.transport
                if self._gateway.config.transport is not None
                else default_sync_transport()
            )
            intercepting = InterceptingTransport(
                raw_transport,
                model=self._profile.model,
                path_mode=endpoint.path_mode,
                api_version=endpoint.api_version,
                timeout=endpoint.timeout,
            )
            provider_lm = build_provider_lm(
                protocol=endpoint.protocol,
                base_url=endpoint.base_url,
                api_key=endpoint.api_key,
                auth_header=endpoint.auth_header,
                default_headers=endpoint.default_headers,
                transport=intercepting,
            )
            self._transport = intercepting
            self._provider_lm = provider_lm
            return endpoint, provider_lm, intercepting

    def _emit_attempt(self, info: dict[str, Any]) -> None:
        sample, candidate = _call_ids.get() if self._role == "task" else (None, None)
        self._on_attempt(
            AttemptRecord(
                run_id=self._run_id,
                phase=self._phase,
                role=self._role,
                model=info["model"],
                request_id=info["request_id"],
                attempt_id=info["attempt_id"],
                attempt_no=info["attempt_no"],
                outcome=info["outcome"],
                usage=info["usage"],
                elapsed_seconds=info["elapsed_seconds"],
                provider_request_id=info["provider_request_id"],
                candidate_id=candidate or self._candidate_id,
                sample_id=sample,
                response_model=info["response_model"],
                error_code=info["error_code"],
                http_status=info["http_status"],
                model_profile_id=self._profile.profile_id,
            )
        )

    def _emit_exchange(self, info: dict[str, Any]) -> None:
        sinks: list[Callable[[ModelCallExchange], None]] = []
        if self._gateway._trace_sink is not None:
            sinks.append(self._gateway._trace_sink)
        if self._on_exchange is not None and self._on_exchange is not self._gateway._trace_sink:
            sinks.append(self._on_exchange)
        if not sinks:
            return
        captured: InterceptedExchange = info["captured"]
        sample, candidate = _call_ids.get() if self._role == "task" else (None, None)
        exchange = ModelCallExchange(
            run_id=self._run_id,
            phase=self._phase,
            role=self._role,
            endpoint_id=self._profile.endpoint_id,
            model=info["model"],
            request_id=info["request_id"],
            attempt_id=info["attempt_id"],
            attempt_no=info["attempt_no"],
            method=captured.method,
            url=captured.url,
            request_headers=captured.request_headers,
            request_body=captured.request_body,
            response_status=info["http_status"],
            response_headers=captured.response_headers,
            response_body=captured.response_body,
            usage=info["usage"],
            elapsed_seconds=info["elapsed_seconds"],
            outcome=info["outcome"],
            provider_request_id=info["provider_request_id"],
            model_profile_id=self._profile.profile_id,
            candidate_id=candidate or self._candidate_id,
            sample_id=sample,
            response_model=info["response_model"],
            error_code=info["error_code"],
        )
        for sink in sinks:
            try:
                sink(exchange)
            except Exception:  # noqa: BLE001, S110
                # Tracing callbacks are strictly non-fatal.
                pass

    def complete(self, request: Request) -> Response:
        # Check cancellation before resolving credentials or constructing clients.
        if self._cancelled():
            req_id = "req-cancelled-preflight"
            self._on_cancel(req_id)
            raise ModelRequestCancelled(req_id)
        _check_request(request, self._profile)
        endpoint, provider_lm, intercepting = self._ensure_client()
        has_sinks = (
            self._gateway._trace_sink is not None or self._on_exchange is not None
        )
        return execute_with_retry(
            provider_lm=provider_lm,
            transport=intercepting,
            request=request,
            max_retries=endpoint.max_retries,
            cancelled=self._cancelled,
            on_cancel=self._on_cancel,
            on_attempt=self._emit_attempt,
            on_failure=self._on_failure,
            on_exchange=self._emit_exchange if has_sinks else None,
            cancel_exc_factory=ModelRequestCancelled,
        )

    def close(self) -> None:
        return None


class _ProfileGatewayEngine:
    """Lazy bindable ``GatewayEngine`` wrapping a single ``(ModelGateway, ModelProfile)`` pair."""

    supports_response_schema = True
    supports_reasoning = True

    def __init__(self, gateway: ModelGateway, profile: ModelProfile, endpoint: EndpointConfig) -> None:
        self._gateway = gateway
        self._profile = profile
        self._endpoint = endpoint
        self.supported_params = _PROTOCOL_PARAMS[endpoint.protocol]

    @property
    def profile(self) -> ModelProfile:
        return self._profile

    def complete(self, request: Request) -> Response:
        raise RuntimeError(
            "unbound ModelGateway profile engine must be bound to an ExecutionContext before calling"
        )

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
        on_exchange: Callable[[ModelCallExchange], None] | None = None,
    ) -> BoundGatewayEngine:
        return _LM15BoundEngine(
            gateway=self._gateway,
            profile=self._profile,
            endpoint=self._endpoint,
            run_id=run_id,
            phase=phase,
            role=role,
            candidate_id=candidate_id,
            cancelled=cancelled,
            on_cancel=on_cancel,
            on_attempt=on_attempt,
            on_failure=on_failure,
            on_exchange=on_exchange,
        )


class ModelGateway:
    """Engine-owned built-in model gateway on top of ``dspy.lm15`` (zero new dependencies)."""

    def __init__(
        self,
        config: GatewayConfig | None = None,
        *,
        trace_sink: Callable[[ModelCallExchange], None] | None = None,
    ) -> None:
        resolved_config = GatewayConfig() if config is None else config
        if not isinstance(resolved_config, GatewayConfig):
            raise TypeError(
                f"config must be a GatewayConfig or None, got {type(resolved_config).__name__}"
            )
        if trace_sink is not None and not callable(trace_sink):
            raise TypeError("trace_sink must be callable or None")
        self._config = resolved_config
        self._trace_sink = trace_sink

    @property
    def config(self) -> GatewayConfig:
        return self._config

    @property
    def trace_sink(self) -> Callable[[ModelCallExchange], None] | None:
        return self._trace_sink

    def resolve_endpoint(self, endpoint_id: str) -> EndpointConfig:
        """Resolve an ``EndpointConfig`` in memory without persisting URLs or credentials."""
        return self._config.resolve_endpoint(endpoint_id)

    def has_endpoint(self, endpoint_id: str) -> bool:
        """Return True when ``endpoint_id`` can be resolved from this gateway's config."""
        try:
            self.resolve_endpoint(endpoint_id)
        except (KeyError, ValueError, TypeError):
            return False
        return True

    def _for_run(self, *profiles: ModelProfile) -> ModelGateway:
        """Pin one route per endpoint while validating each role's generation options."""
        endpoints: dict[str, EndpointConfig] = {}
        for profile in profiles:
            if not isinstance(profile, ModelProfile):
                raise TypeError("Expected a ModelProfile")
            endpoint, _ = self._resolve_binding(profile, endpoints.get(profile.endpoint_id))
            endpoints[profile.endpoint_id] = endpoint
        return ModelGateway(
            GatewayConfig(endpoints=endpoints, transport=self._config.transport),
            trace_sink=self._trace_sink,
        )

    def _resolve_binding(
        self, profile: ModelProfile, endpoint: EndpointConfig | None = None,
    ) -> tuple[EndpointConfig, dict[str, Any]]:
        try:
            if endpoint is None:
                endpoint = self.resolve_endpoint(profile.endpoint_id)
        except KeyError as exc:
            raise ValueError(
                f"endpoint_id {profile.endpoint_id!r} for profile {profile.profile_id!r} "
                "is not configured in GatewayConfig"
            ) from exc
        except Exception as exc:
            raise ValueError(
                f"invalid endpoint binding for {profile.endpoint_id!r}: {type(exc).__name__}"
            ) from exc
        kwargs = build_lm_kwargs_from_profile(profile, protocol=endpoint.protocol)
        if endpoint.api_key is None:
            raise ValueError(f"Missing credential for endpoint {profile.endpoint_id!r}")
        return endpoint, kwargs

    def validate_profile(self, profile: ModelProfile) -> tuple[str, ...]:
        """Read-only preflight check returning error messages (empty tuple when valid)."""
        if not isinstance(profile, ModelProfile):
            return (f"expected ModelProfile, got {type(profile).__name__}",)
        try:
            self._resolve_binding(profile)
        except ValueError as exc:
            return (str(exc),)
        return ()

    def create_template_lm(self, profile: ModelProfile) -> BaseLM:
        """Construct an unbound bindable ``dspy.LM`` template for ``profile`` (zero network I/O)."""
        if not isinstance(profile, ModelProfile):
            raise TypeError(f"profile must be a ModelProfile, got {type(profile).__name__}")
        endpoint, lm_kwargs = self._resolve_binding(profile)
        engine = _ProfileGatewayEngine(self, profile, endpoint)
        return BaseLM(
            profile.model,
            model_type="responses" if endpoint.protocol == "openai-responses" else "chat",
            engine=engine,
            cache=False,
            num_retries=0,
            **lm_kwargs,
        )

    def bind_profile(
        self,
        profile: ModelProfile,
        context: Any,
        *,
        phase: ExecutionPhase,
        role: ModelRole,
        candidate_id: str | None = None,
    ) -> BaseLM:
        """Create and bind a per-run ``dspy.LM`` for ``profile`` onto ``context``."""
        template = self.create_template_lm(profile)
        return bind_lm(template, context, phase=phase, role=role, candidate_id=candidate_id)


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
    bind_kwargs: dict[str, Any] = {
        "run_id": context.run_id,
        "phase": phase,
        "role": role,
        "candidate_id": candidate_id,
        "cancelled": scope.should_abort,
        "on_cancel": scope.record_interception,
        "on_attempt": scope.record_attempt,
        "on_failure": scope.record_failure,
    }
    if isinstance(engine, _ProfileGatewayEngine):
        bind_kwargs["on_exchange"] = getattr(context, "trace_sink", None)
    backend = engine.bind(**bind_kwargs)
    if not callable(getattr(backend, "complete", None)):
        raise TypeError("gateway bind(...) must return an engine implementing complete(Request)")
    return BaseLM.copy(template, engine=backend, cache=False, num_retries=0)
