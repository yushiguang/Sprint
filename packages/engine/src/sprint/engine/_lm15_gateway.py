"""Low-level ``dspy.lm15`` HTTP transport, URL rewriting, sanitization, and retry helpers.

This module intentionally imports ONLY stdlib and ``dspy.lm15`` (no ``sprint.engine`` imports)
so ``gateway.py`` can delegate to it without circular dependencies.
"""

from __future__ import annotations

import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from dspy.lm15 import (
    RETRYABLE_ERRORS,
    AccessPolicy,
    OpenAIChatLM,
    OpenAILM,
    Request,
    Response,
    TransportError,
    Usage,
)
from dspy.lm15 import (
    TimeoutError as LM15TimeoutError,
)

__all__ = [
    "InterceptedExchange",
    "InterceptingTransport",
    "build_access_policy",
    "build_lm_kwargs_from_profile",
    "build_provider_lm",
    "default_sync_transport",
    "execute_with_retry",
    "extract_provider_request_id",
    "rewrite_endpoint_url",
    "sanitize_headers",
    "sanitize_url",
]

_SENSITIVE_HEADER_EXACT = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "api-key",
        "x-api-key",
        "cookie",
        "set-cookie",
        "x-auth-token",
        "x-access-token",
        "ocp-apim-subscription-key",
    }
)
_SENSITIVE_HEADER_SUBSTRINGS = (
    "authorization",
    "api-key",
    "apikey",
    "cookie",
    "token",
    "secret",
    "password",
    "credential",
)
_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "api-key",
        "api_key",
        "apikey",
        "key",
        "token",
        "access_token",
        "auth",
        "secret",
        "password",
        "sig",
        "signature",
    }
)
_REQUEST_ID_HEADERS = (
    "x-request-id",
    "request-id",
    "openai-request-id",
    "apim-request-id",
    "x-ms-request-id",
)
_RESERVED_LM_KWARGS = frozenset(
    {
        "model",
        "engine",
        "async_engine",
        "cache",
        "num_retries",
        "callbacks",
        "provider",
        "api_key",
        "base_url",
        "headers",
        "api_base",
    }
)
_MAX_RETRY_SLEEP_SECONDS = 5.0
_CANCEL_POLL_SLICE_SECONDS = 0.05


def _is_sensitive_header(name: str) -> bool:
    lower = name.strip().lower()
    if lower in _SENSITIVE_HEADER_EXACT:
        return True
    return any(sub in lower for sub in _SENSITIVE_HEADER_SUBSTRINGS)


def sanitize_headers(
    headers: Mapping[str, str] | Iterable[tuple[str, str]] | None,
) -> Mapping[str, str]:
    """Return an immutable header mapping with auth, cookie, and secret headers stripped."""
    if headers is None:
        return MappingProxyType({})
    items = headers.items() if isinstance(headers, Mapping) else headers
    cleaned: dict[str, str] = {}
    for key, value in items:
        key_str = str(key)
        if _is_sensitive_header(key_str):
            continue
        cleaned[key_str] = str(value)
    return MappingProxyType(cleaned)


def sanitize_url(url: str) -> str:
    """Strip sensitive query parameter values while preserving routing parameters like api-version."""
    parsed = urllib.parse.urlsplit(url)
    if not parsed.query:
        return url
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    cleaned = [
        (k, v)
        for k, v in pairs
        if k.strip().lower() not in _SENSITIVE_QUERY_KEYS
    ]
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(cleaned), parsed.fragment)
    )


def rewrite_endpoint_url(
    url: str,
    *,
    model: str,
    path_mode: str,
    api_version: str | None,
) -> str:
    """Apply ``direct`` vs ``azure-deployment`` path rewriting and optional ``api-version``."""
    parsed = urllib.parse.urlsplit(url)
    path = parsed.path

    if path_mode == "azure-deployment":
        encoded_model = urllib.parse.quote(model, safe="")
        for suffix in ("/chat/completions", "/responses"):
            if path.endswith(suffix):
                prefix = path[: -len(suffix)].rstrip("/")
                path = f"{prefix}/openai/deployments/{encoded_model}{suffix}"
                break

    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    if api_version is not None:
        has_version = any(k.lower() == "api-version" for k, _ in query_pairs)
        if not has_version:
            query_pairs.append(("api-version", api_version))

    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, path, urllib.parse.urlencode(query_pairs), parsed.fragment)
    )


def extract_provider_request_id(
    headers: Iterable[tuple[str, str]] | Mapping[str, str] | None,
    fallback: str | None = None,
) -> str | None:
    """Extract a provider request identifier from common response headers or body fallback."""
    if headers is not None:
        items = list(headers.items()) if isinstance(headers, Mapping) else list(headers)
        lowered = {str(k).strip().lower(): str(v) for k, v in items}
        for header_name in _REQUEST_ID_HEADERS:
            val = lowered.get(header_name)
            if val is not None and val.strip():
                return val.strip()
    if type(fallback) is str and fallback.strip():
        return fallback.strip()
    return None


def build_access_policy(
    *,
    protocol: str,
    auth_header: str,
    default_headers: Mapping[str, str],
) -> AccessPolicy:
    """Construct a ``dspy.lm15.AccessPolicy`` enforcing exact auth header and static headers."""
    provider = "openai" if protocol == "openai-responses" else "openai-chat"
    scheme: tuple[str, ...] = ("api-key",) if auth_header == "api-key" else ("bearer",)
    headers = tuple((str(k), str(v)) for k, v in default_headers.items())
    return AccessPolicy(
        provider=provider,
        auth_scheme=scheme,  # type: ignore[arg-type]
        headers=headers,
    )


def default_sync_transport() -> Any:
    """Return ``dspy.lm15``'s built-in stdlib sync HTTP transport (zero new dependencies)."""
    from dspy._vendor.lm15.providers.base import default_transport

    return default_transport()


@dataclass(frozen=True)
class InterceptedExchange:
    """Thread-local capture of a single outbound HTTP attempt (headers and URL sanitized)."""

    method: str
    url: str
    request_headers: Mapping[str, str]
    request_body: str
    response_status: int | None
    response_headers: Mapping[str, str]
    response_body: str | None
    provider_request_id: str | None


class InterceptingTransport:
    """Thread-safe ``SyncTransport`` wrapper handling Azure routing, timeouts, and capture."""

    def __init__(
        self,
        inner: Any,
        *,
        model: str,
        path_mode: str,
        api_version: str | None,
        timeout: float,
    ) -> None:
        self._inner = inner
        self._model = model
        self._path_mode = path_mode
        self._api_version = api_version
        self._timeout = timeout
        self._local = threading.local()

    def reset_last(self) -> None:
        self._local.last = None

    def take_last(self) -> InterceptedExchange | None:
        last = getattr(self._local, "last", None)
        self._local.last = None
        return last

    def stream(self, request: Any) -> Any:
        from dspy._vendor.lm15.transports import TransportRequest, TransportResponse

        rewritten_url = rewrite_endpoint_url(
            request.url,
            model=self._model,
            path_mode=self._path_mode,
            api_version=self._api_version,
        )
        wire_request = TransportRequest(
            method=request.method,
            url=rewritten_url,
            headers=list(request.headers),
            body=request.body,
            connect_timeout=(
                request.connect_timeout if request.connect_timeout is not None else self._timeout
            ),
            read_timeout=(
                request.read_timeout if request.read_timeout is not None else self._timeout
            ),
            write_timeout=(
                request.write_timeout if request.write_timeout is not None else self._timeout
            ),
            _admit=getattr(request, "_admit", None),
        )
        safe_url = sanitize_url(rewritten_url)
        safe_req_headers = sanitize_headers(wire_request.headers)
        req_body_text = (
            wire_request.body.decode("utf-8", errors="replace")
            if isinstance(wire_request.body, (bytes, bytearray))
            else str(wire_request.body)
        )
        self._local.last = InterceptedExchange(
            method=wire_request.method,
            url=safe_url,
            request_headers=safe_req_headers,
            request_body=req_body_text,
            response_status=None,
            response_headers=MappingProxyType({}),
            response_body=None,
            provider_request_id=None,
        )

        with self._inner.stream(wire_request) as resp:
            raw_body = resp.read()
            resp_headers = list(resp.headers)
            prov_req_id = extract_provider_request_id(resp_headers)
            self._local.last = InterceptedExchange(
                method=wire_request.method,
                url=safe_url,
                request_headers=safe_req_headers,
                request_body=req_body_text,
                response_status=int(resp.status),
                response_headers=sanitize_headers(resp_headers),
                response_body=raw_body.decode("utf-8", errors="replace"),
                provider_request_id=prov_req_id,
            )
            return TransportResponse(
                status=resp.status,
                reason=resp.reason,
                headers=resp_headers,
                http_version=resp.http_version,
                chunks=iter((raw_body,)),
                release=lambda _done: None,
            )

    def close(self) -> None:
        # Inner transport ownership belongs to GatewayConfig / caller.
        return None


def build_provider_lm(
    *,
    protocol: str,
    base_url: str,
    api_key: str | Callable[[], str] | None,
    auth_header: str,
    default_headers: Mapping[str, str],
    transport: InterceptingTransport,
) -> OpenAIChatLM | OpenAILM:
    """Build a ``dspy.lm15`` OpenAI Chat or Responses adapter backed by ``transport``."""
    access = build_access_policy(
        protocol=protocol,
        auth_header=auth_header,
        default_headers=default_headers,
    )
    normalized_base = base_url.rstrip("/")
    if protocol == "openai-responses":
        return OpenAILM(
            api_key=api_key,
            base_url=normalized_base,
            access=access,
            transport=transport,
        )
    if protocol in ("openai-chat", "azure-openai"):
        return OpenAIChatLM(
            api_key=api_key,
            base_url=normalized_base,
            access=access,
            transport=transport,
        )
    raise ValueError(f"unsupported endpoint protocol: {protocol!r}")


def _to_plain_option(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_plain_option(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _to_plain_option(v) for k, v in value.items()}
    return value


def build_lm_kwargs_from_profile(profile: Any) -> dict[str, Any]:
    """Convert declarative ``ModelProfile`` behavioral options into ``dspy.LM`` kwargs."""
    kwargs: dict[str, Any] = {}
    for field_name in ("temperature", "top_p", "max_tokens", "reasoning_effort", "seed"):
        val = getattr(profile, field_name, None)
        if val is not None:
            kwargs[field_name] = val
    extra = getattr(profile, "extra_options", None)
    if extra:
        for key, value in extra.items():
            key_str = str(key)
            if key_str.lower() in _RESERVED_LM_KWARGS:
                raise ValueError(
                    f"ModelProfile.extra_options cannot override reserved LM argument {key_str!r}"
                )
            kwargs[key_str] = _to_plain_option(value)
    return kwargs


def _sleep_cancellable(delay: float, cancelled: Callable[[], bool]) -> bool:
    """Sleep up to ``delay`` seconds in small slices; return True if cancelled early."""
    remaining = min(max(0.0, delay), _MAX_RETRY_SLEEP_SECONDS)
    deadline = time.monotonic() + remaining
    while True:
        if cancelled():
            return True
        left = deadline - time.monotonic()
        if left <= 0.0:
            return False
        time.sleep(min(left, _CANCEL_POLL_SLICE_SECONDS))


def _is_unknown_outcome_error(exc: Exception) -> bool:
    return isinstance(exc, (LM15TimeoutError, TransportError, TimeoutError))


def execute_with_retry(
    *,
    provider_lm: OpenAIChatLM | OpenAILM,
    transport: InterceptingTransport,
    request: Request,
    max_retries: int,
    cancelled: Callable[[], bool],
    on_cancel: Callable[[str], None],
    on_attempt: Callable[[dict[str, Any]], None],
    on_failure: Callable[[Exception], None],
    on_exchange: Callable[[dict[str, Any]], None] | None,
    cancel_exc_factory: Callable[[str], Exception],
) -> Response:
    """Execute ``provider_lm.complete(request)`` with cancellation, retries, metering, and trace."""
    request_id = f"req-{uuid.uuid4().hex}"
    attempt_no = 0

    while True:
        if cancelled():
            on_cancel(request_id)
            raise cancel_exc_factory(request_id)

        attempt_no += 1
        attempt_id = f"att-{uuid.uuid4().hex}"
        transport.reset_last()
        started = time.monotonic()

        try:
            response = provider_lm.complete(request)
        except Exception as exc:
            elapsed = max(0.0, time.monotonic() - started)
            captured = transport.take_last()
            raw_usage = getattr(exc, "usage", None)
            usage = raw_usage if isinstance(raw_usage, Usage) else Usage()
            raw_status = captured.response_status if captured is not None else None
            if raw_status is None:
                exc_status = getattr(exc, "status", None)
                if type(exc_status) is int and 100 <= exc_status <= 599:
                    raw_status = exc_status
            prov_id = (
                captured.provider_request_id if captured is not None else None
            ) or extract_provider_request_id(None, getattr(exc, "request_id", None))
            outcome = "unknown" if _is_unknown_outcome_error(exc) else "error"
            raw_code = getattr(exc, "code", None)
            error_code = (
                str(raw_code)
                if type(raw_code) is str and raw_code.strip()
                else type(exc).__name__
            )

            on_attempt(
                {
                    "model": request.model,
                    "request_id": request_id,
                    "attempt_id": attempt_id,
                    "attempt_no": attempt_no,
                    "outcome": outcome,
                    "usage": usage,
                    "elapsed_seconds": elapsed,
                    "http_status": raw_status,
                    "provider_request_id": prov_id,
                    "error_code": error_code,
                }
            )
            if on_exchange is not None:
                on_exchange(
                    {
                        "model": request.model,
                        "request_id": request_id,
                        "attempt_id": attempt_id,
                        "attempt_no": attempt_no,
                        "captured": captured,
                        "usage": usage,
                        "elapsed_seconds": elapsed,
                        "outcome": outcome,
                        "http_status": raw_status,
                        "provider_request_id": prov_id,
                        "error_code": error_code,
                    }
                )

            retryable = isinstance(exc, RETRYABLE_ERRORS)
            if retryable and attempt_no <= max_retries:
                if cancelled():
                    on_cancel(request_id)
                    raise cancel_exc_factory(request_id) from exc
                retry_after = getattr(exc, "retry_after", None)
                if isinstance(retry_after, (int, float)) and retry_after >= 0.0:
                    delay = float(retry_after)
                else:
                    delay = min(0.25 * (2 ** (attempt_no - 1)), _MAX_RETRY_SLEEP_SECONDS)
                if _sleep_cancellable(delay, cancelled):
                    on_cancel(request_id)
                    raise cancel_exc_factory(request_id) from exc
                continue

            on_failure(exc)
            raise

        elapsed = max(0.0, time.monotonic() - started)
        captured = transport.take_last()
        raw_usage = getattr(response, "usage", None)
        usage = raw_usage if isinstance(raw_usage, Usage) else Usage()
        model_name = (
            response.model
            if type(getattr(response, "model", None)) is str and response.model.strip()
            else request.model
        )
        raw_status = captured.response_status if captured is not None else None
        prov_id = (
            captured.provider_request_id if captured is not None else None
        ) or extract_provider_request_id(None, getattr(response, "id", None))

        on_attempt(
            {
                "model": model_name,
                "request_id": request_id,
                "attempt_id": attempt_id,
                "attempt_no": attempt_no,
                "outcome": "ok",
                "usage": usage,
                "elapsed_seconds": elapsed,
                "http_status": raw_status,
                "provider_request_id": prov_id,
                "error_code": None,
            }
        )
        if on_exchange is not None:
            on_exchange(
                {
                    "model": model_name,
                    "request_id": request_id,
                    "attempt_id": attempt_id,
                    "attempt_no": attempt_no,
                    "captured": captured,
                    "usage": usage,
                    "elapsed_seconds": elapsed,
                    "outcome": "ok",
                    "http_status": raw_status,
                    "provider_request_id": prov_id,
                    "error_code": None,
                }
            )
        return response
