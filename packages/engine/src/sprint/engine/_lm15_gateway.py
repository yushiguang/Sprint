"""Low-level ``dspy.lm15`` HTTP transport, URL rewriting, sanitization, and retry helpers.

Only this adapter needs the transport constructors not re-exported by ``dspy.lm15``.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from importlib import import_module
from types import MappingProxyType
from typing import Any, Protocol, cast, get_args

from dspy.lm15 import (
    RETRYABLE_ERRORS,
    AccessPolicy,
    Config,
    ErrorCode,
    OpenAIChatLM,
    OpenAILM,
    ProviderError,
    Reasoning,
    Request,
    Response,
    TransportError,
    Usage,
)
from dspy.lm15 import (
    TimeoutError as LM15TimeoutError,
)

from ._contracts import _EXTRA_OPTIONS, _MODEL_FIELDS, ModelProfile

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

_REQUEST_ID_HEADERS = (
    "x-request-id",
    "request-id",
    "openai-request-id",
    "apim-request-id",
    "x-ms-request-id",
)
_TRACE_HEADERS = frozenset(
    {"content-type", "retry-after", "x-tenant", "x-trace-id", *_REQUEST_ID_HEADERS}
)
_REQUEST_ID = re.compile(r"[\w.:-]{1,160}", re.ASCII)
_RESPONSE_MODEL = re.compile(r"[\w.:-][\w.+:/-]{0,255}")
_CHAT_PARAMS = frozenset({"response_format", *_MODEL_FIELDS, *_EXTRA_OPTIONS})
_PROTOCOL_PARAMS = {
    "openai-chat": _CHAT_PARAMS,
    "azure-openai": _CHAT_PARAMS,
    # lm15 drops seed/penalties, and only emulates stop by streaming on Responses.
    "openai-responses": _CHAT_PARAMS - _EXTRA_OPTIONS - {"seed"},
}
_MAX_RETRY_SLEEP_SECONDS = 5.0
_CANCEL_POLL_SLICE_SECONDS = 0.05


class _WireRequest(Protocol):
    method: str
    url: str
    headers: list[tuple[str, str]]
    body: bytes
    connect_timeout: float | None
    read_timeout: float | None
    write_timeout: float | None


class _WireResponse(Protocol):
    status: int
    reason: str
    headers: list[tuple[str, str]]
    http_version: str

    def read(self) -> bytes: ...


class _SyncTransport(Protocol):
    def stream(self, request: _WireRequest) -> AbstractContextManager[_WireResponse]: ...


class _TransportAPI(Protocol):
    """Pinned DSPy transport factories; keep its nested typed package out of our API."""

    def StdlibTransport(self) -> _SyncTransport: ...
    def TransportRequest(
        self, *, method: str, url: str, headers: list[tuple[str, str]], body: bytes,
        connect_timeout: float, read_timeout: float, write_timeout: float,
        _admit: Callable[[], None] | None,
    ) -> _WireRequest: ...
    def TransportResponse(
        self, *, status: int, reason: str, headers: list[tuple[str, str]], http_version: str,
        chunks: Iterator[bytes], release: Callable[[bool], None],
    ) -> AbstractContextManager[_WireResponse]: ...


_transports = cast(_TransportAPI, import_module("dspy._vendor.lm15.transports"))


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
        if key_str.lower() not in _TRACE_HEADERS or "\r" in str(value) or "\n" in str(value):
            continue
        if key_str.lower() in _REQUEST_ID_HEADERS and not _REQUEST_ID.fullmatch(str(value).strip()):
            continue
        cleaned[key_str] = str(value)
    return MappingProxyType(cleaned)


def sanitize_url(url: str) -> str:
    """Expose HTTP routing only, never userinfo, arbitrary query parameters or fragments."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return ""
        host = parsed.hostname
        if ":" in host:
            host = f"[{host}]"
        if parsed.port is not None:
            host += f":{parsed.port}"
    except ValueError:
        return ""
    versions = [
        ("api-version", val)
        for key, val in urllib.parse.parse_qsl(parsed.query)
        if key.lower() == "api-version" and re.fullmatch(r"[0-9][0-9a-zA-Z.-]{0,39}", val)
    ]
    return urllib.parse.urlunsplit(
        (parsed.scheme, host, parsed.path, urllib.parse.urlencode(versions[:1]), "")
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
            if val is not None and _REQUEST_ID.fullmatch(val.strip()):
                return val.strip()
    if type(fallback) is str and _REQUEST_ID.fullmatch(fallback.strip()):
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
    headers = tuple((str(k), str(v)) for k, v in default_headers.items())
    return AccessPolicy(
        provider=provider,
        auth_scheme=("api-key",) if auth_header == "api-key" else ("bearer",),
        headers=headers,
    )


def default_sync_transport() -> _SyncTransport:
    """Return ``dspy.lm15``'s built-in stdlib sync HTTP transport (zero new dependencies)."""
    return _transports.StdlibTransport()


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


class _SendCancelled(Exception):
    """Cancellation accepted during request preparation, before an HTTP attempt."""


class InterceptingTransport:
    """Thread-safe ``SyncTransport`` wrapper handling Azure routing, timeouts, and capture."""

    def __init__(
        self,
        inner: _SyncTransport,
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

    def reset_last(self, cancelled: Callable[[], bool] | None = None) -> None:
        self._local.last = None
        self._local.cancelled = cancelled

    def take_last(self) -> InterceptedExchange | None:
        last = getattr(self._local, "last", None)
        self.reset_last()
        return last

    def stream(self, request: _WireRequest) -> AbstractContextManager[_WireResponse]:
        rewritten_url = rewrite_endpoint_url(
            request.url,
            model=self._model,
            path_mode=self._path_mode,
            api_version=self._api_version,
        )
        wire_request = _transports.TransportRequest(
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
        outgoing = InterceptedExchange(
            method=wire_request.method,
            url=safe_url,
            request_headers=safe_req_headers,
            request_body=wire_request.body.decode("utf-8", errors="replace"),
            response_status=None,
            response_headers=MappingProxyType({}),
            response_body=None,
            provider_request_id=None,
        )

        # Credential callbacks run after the retry loop's initial cancellation check.
        cancelled = getattr(self._local, "cancelled", None)
        if cancelled is not None and cancelled():
            raise _SendCancelled
        self._local.last = outgoing
        with self._inner.stream(wire_request) as resp:
            raw_body = resp.read()
            resp_headers = list(resp.headers)
            prov_req_id = extract_provider_request_id(resp_headers)
            self._local.last = replace(
                outgoing,
                response_status=int(resp.status),
                response_headers=sanitize_headers(resp_headers),
                response_body=raw_body.decode("utf-8", errors="replace"),
                provider_request_id=prov_req_id,
            )
            return _transports.TransportResponse(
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


def build_lm_kwargs_from_profile(
    profile: ModelProfile, *, protocol: str = "openai-chat",
) -> dict[str, Any]:
    """Never rely on a provider silently adapting unsupported options."""
    kwargs = profile._generation_options()
    unsupported = kwargs.keys() - _PROTOCOL_PARAMS[protocol]
    if unsupported:
        raise ValueError(f"{protocol} does not support {', '.join(sorted(unsupported))}")
    if kwargs.get("reasoning_effort") == "off":
        kwargs["reasoning_effort"] = "none"  # DSPy's OpenAI vocabulary.
    return kwargs


def _check_request(request: Request, profile: ModelProfile) -> None:
    """Only the adapter's signature-derived schema may vary between predictors."""
    options = profile._generation_options()
    effort = options.pop("reasoning_effort", None)
    if effort is not None:
        # DSPy enables reasoning summaries for non-off levels in build_request().
        options["reasoning"] = Reasoning(effort=effort, summary=None if effort == "off" else "auto")
    if request.model != profile.model or request.tools or (
        replace(request.config, response_format=None) != Config(**options)
    ):
        raise ValueError("A predictor cannot override ModelProfile settings")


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


def _response_alias(payload: Mapping[str, Any]) -> str | None:
    # lm15 fills Response.model from the request when the actual body omits it.
    alias = payload.get("model")
    if type(alias) is str and "//" not in alias and _RESPONSE_MODEL.fullmatch(alias):
        return alias
    return None


def _responses_completed(payload: Mapping[str, Any]) -> bool:
    if payload.get("error") is not None or payload.get("incomplete_details") is not None:
        return False
    if "status" in payload:
        return payload["status"] == "completed"
    # Some synchronous proxies omit status but still return the generated output.
    return bool(payload.get("output") or payload.get("output_text"))


def _error_payload(body: str | None) -> dict[str, Any]:
    if not body:
        return {}
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _failed_usage(exc: Exception, payload: Mapping[str, Any]) -> Usage:
    """HTTP errors can carry usage discarded by the provider's error projection."""
    reported = getattr(exc, "usage", None)
    if not isinstance(reported, Usage) or reported == Usage():
        reported = getattr(getattr(exc, "partial", None), "usage", None)
    fallback = reported if isinstance(reported, Usage) else Usage()
    if fallback != Usage():
        return fallback
    usage = payload.get("usage")
    if not isinstance(usage, dict) and isinstance(payload.get("error"), dict):
        usage = payload["error"].get("usage")
    if not isinstance(usage, dict):
        return fallback

    def count(data: Any, *names: str) -> int | None:
        if isinstance(data, dict):
            for name in names:
                value = data.get(name)
                if type(value) is int and value >= 0:
                    return value
        return None

    inputs = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    outputs = usage.get("completion_tokens_details") or usage.get("output_tokens_details")
    try:
        return Usage(
            input_tokens=count(usage, "prompt_tokens", "input_tokens"),
            output_tokens=count(usage, "completion_tokens", "output_tokens"),
            total_tokens=count(usage, "total_tokens"),
            cache_read_tokens=count(inputs, "cached_tokens"),
            cache_write_tokens=count(inputs, "cache_write_tokens"),
            reasoning_tokens=count(outputs, "reasoning_tokens"),
            input_audio_tokens=count(inputs, "audio_tokens"),
            output_audio_tokens=count(outputs, "audio_tokens"),
        )
    except (ValueError, TypeError):
        # Inconsistent provider counters must never mask the actual failure.
        return fallback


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

    def publish(
        captured: InterceptedExchange,
        *,
        usage: Usage,
        outcome: str,
        provider_id: str | None,
        response_model: str | None = None,
        error_code: str | None = None,
    ) -> None:
        info = {
            "model": request.model,
            "response_model": response_model,
            "request_id": request_id,
            "attempt_id": f"att-{uuid.uuid4().hex}",
            "attempt_no": attempt_no,
            "outcome": outcome,
            "usage": usage,
            "elapsed_seconds": max(0.0, time.monotonic() - started),
            "http_status": captured.response_status,
            "provider_request_id": captured.provider_request_id
            or extract_provider_request_id(None, provider_id),
            "error_code": error_code,
        }
        on_attempt(info)
        if on_exchange is not None:
            on_exchange({**info, "captured": captured})

    while True:
        if cancelled():
            on_cancel(request_id)
            raise cancel_exc_factory(request_id)

        attempt_no += 1
        transport.reset_last(cancelled)
        started = time.monotonic()

        try:
            response = provider_lm.complete(request)
            payload = response.provider_data or {}
            if isinstance(provider_lm, OpenAILM) and not _responses_completed(payload):
                raise ProviderError(
                    "Responses operation did not complete",
                    request_id=extract_provider_request_id(None, response.id),
                )
        except _SendCancelled as exc:
            transport.reset_last()
            on_cancel(request_id)
            raise cancel_exc_factory(request_id) from exc
        except Exception as exc:
            captured = transport.take_last()
            if captured is None:
                # Credentials and payload preparation run before stream() is entered.
                on_failure(exc)
                raise
            raw_code = getattr(exc, "code", None)
            payload = _error_payload(captured.response_body)
            publish(
                captured,
                usage=_failed_usage(exc, payload),
                response_model=_response_alias(payload),
                outcome="unknown" if _is_unknown_outcome_error(exc) else "error",
                provider_id=getattr(exc, "request_id", None),
                error_code=raw_code if type(raw_code) is str and raw_code in get_args(ErrorCode)
                else "provider",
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

        captured = transport.take_last()
        if captured is not None:
            publish(
                captured,
                usage=response.usage,
                outcome="ok",
                provider_id=response.id,
                response_model=_response_alias(payload),
            )
        return response
