"""Internal thin DSPy BaseLM <-> ModelGateway bridge.

This private module is part of the ``runtime`` domain and intentionally has no
runtime imports from :mod:`sprint.engine.gateway` so the dependency graph stays
acyclic (``gateway -> _gateway_bridge -> _contracts``).
"""

from __future__ import annotations

import base64
import time
import uuid
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from dspy.clients.base_lm import BaseLM
from dspy.lm15 import (
    Config,
    ImagePart,
    Message,
    Reasoning,
    Request,
    Response,
    TextPart,
    Usage,
)

from ._contracts import _MODEL_FIELDS, InferenceSpec

_BASE_SUPPORTED_PARAMS = frozenset({*_MODEL_FIELDS, "reasoning"})
_SCHEMA_SUPPORTED_PARAMS = frozenset({"response_format", *_BASE_SUPPORTED_PARAMS})


@dataclass(frozen=True)
class _BridgeTypes:
    """Domain types and scope ContextVar supplied by ``gateway.py``."""

    usage_fields: tuple[str, ...]
    call_ids: ContextVar[tuple[str | None, str | None]]
    text_content: type[Any]
    image_content: type[Any]
    chat_message: type[Any]
    token_usage: type[Any]
    model_request: type[Any]
    model_response: type[Any]
    model_gateway_error: type[BaseException]
    model_budget_exhausted_error: type[BaseException]
    model_request_cancelled: type[BaseException]
    attempt_record: type[Any]


def is_bindable_engine(engine: Any) -> bool:
    """Return True when ``engine`` exposes the gateway ``bind(...)`` interface."""
    return engine is not None and not isinstance(engine, str) and callable(
        getattr(engine, "bind", None)
    )


def _to_dspy_usage(usage: Any | None, usage_fields: tuple[str, ...]) -> Usage:
    if usage is None:
        return Usage()
    return Usage(**{f: getattr(usage, f) for f in usage_fields})


def _from_dspy_usage(
    usage: Any,
    token_usage_cls: type[Any],
    usage_fields: tuple[str, ...],
) -> Any:
    if isinstance(usage, token_usage_cls):
        return usage
    if isinstance(usage, Usage):
        return token_usage_cls(**{f: getattr(usage, f) for f in usage_fields})
    return token_usage_cls()


def _translate_parts(parts: tuple[Any, ...], types: _BridgeTypes) -> tuple[Any, ...]:
    translated: list[Any] = []
    for part in parts:
        if isinstance(part, TextPart):
            translated.append(types.text_content(text=part.text))
        elif isinstance(part, ImagePart):
            if part.url is not None:
                translated.append(
                    types.image_content(
                        url=part.url,
                        media_type=part.media_type,
                        detail=part.detail,
                    )
                )
            elif part.data is not None:
                raw_b64 = part.data
                if raw_b64.startswith("data:") and "," in raw_b64:
                    raw_b64 = raw_b64.split(",", 1)[1]
                translated.append(
                    types.image_content(
                        data=base64.b64decode(raw_b64),
                        media_type=part.media_type,
                        detail=part.detail,
                    )
                )
            elif part.path is not None:
                translated.append(
                    types.image_content(
                        data=Path(part.path).read_bytes(),
                        media_type=part.media_type,
                        detail=part.detail,
                    )
                )
            else:
                raise ValueError("ImagePart must carry url, data, or path")
        else:
            raise TypeError(f"unsupported prompt part type: {type(part).__name__}")
    return tuple(translated)


def _translate_messages(request: Request, types: _BridgeTypes) -> tuple[Any, ...]:
    out: list[Any] = []
    if request.system is not None:
        if type(request.system) is str:
            out.append(types.chat_message(role="system", content=request.system))
        else:
            out.append(
                types.chat_message(role="system", content=_translate_parts(request.system, types))
            )
    for msg in request.messages:
        if len(msg.parts) == 1 and isinstance(msg.parts[0], TextPart):
            out.append(types.chat_message(role=msg.role, content=msg.parts[0].text))
        else:
            out.append(
                types.chat_message(role=msg.role, content=_translate_parts(msg.parts, types))
            )
    return tuple(out)


def _check_dspy_request(request: Request, model_id: str, inference: InferenceSpec) -> None:
    """Reject any predictor attempt to override bound ``InferenceSpec`` settings."""
    options = inference._canonical_dict()
    effort = options.pop("reasoning_effort", None)
    if effort is not None:
        options["reasoning"] = Reasoning(
            effort=effort,
            summary=None if effort == "off" else "auto",
        )
    if request.model != model_id or request.tools or (
        replace(request.config, response_format=None) != Config(**options)
    ):
        raise ValueError("A predictor cannot override InferenceSpec settings")


def _build_lm_kwargs(inference: InferenceSpec) -> dict[str, Any]:
    kwargs = inference._canonical_dict()
    if kwargs.get("reasoning_effort") == "off":
        kwargs["reasoning_effort"] = "none"  # DSPy's OpenAI vocabulary.
    return kwargs


class _BoundHostGatewayEngine:
    """Per-run DSPy engine bridging ``dspy.lm15.Request`` to host ``ModelGateway``."""

    supports_reasoning = True
    _metered_transport = True

    def __init__(
        self,
        *,
        gateway: Any,
        model_id: str,
        inference: InferenceSpec,
        capabilities: Any,
        types: _BridgeTypes,
        run_id: str,
        phase: str,
        role: str,
        candidate_id: str | None,
        cancelled: Callable[[], bool],
        on_cancel: Callable[[str], None],
        on_attempt: Callable[[Any], None],
        on_failure: Callable[[Exception], None],
        on_budget_exhausted: Callable[[Exception], None] | None = None,
    ) -> None:
        self._gateway = gateway
        self._model_id = model_id
        self._inference = inference
        self._capabilities = capabilities
        self._types = types
        self._run_id = run_id
        self._phase = phase
        self._role = role
        self._candidate_id = candidate_id
        self._cancelled = cancelled
        self._on_cancel = on_cancel
        self._on_attempt = on_attempt
        self._on_failure = on_failure
        self._on_budget_exhausted = on_budget_exhausted or on_failure
        use_schema = role == "task" and capabilities.supports_response_schema
        self.supports_response_schema = use_schema
        self.supported_params = (
            _SCHEMA_SUPPORTED_PARAMS if use_schema else _BASE_SUPPORTED_PARAMS
        )

    def _emit_attempt(
        self,
        *,
        request_id: str,
        attempt_id: str,
        outcome: str,
        usage: Any,
        elapsed_seconds: float,
        attempt_count: int,
        provider_request_id: str | None = None,
        response_model: str | None = None,
        error_code: str | None = None,
        http_status: int | None = None,
    ) -> None:
        sample, candidate = (
            self._types.call_ids.get() if self._role == "task" else (None, None)
        )
        self._on_attempt(
            self._types.attempt_record(
                run_id=self._run_id,
                phase=self._phase,
                role=self._role,
                model=response_model or self._model_id,
                request_id=request_id,
                attempt_id=attempt_id,
                attempt_no=1,
                attempt_count=attempt_count,
                outcome=outcome,
                usage=usage,
                elapsed_seconds=elapsed_seconds,
                provider_request_id=provider_request_id,
                candidate_id=candidate or self._candidate_id,
                sample_id=sample,
                error_code=error_code,
                http_status=http_status,
                model_id=self._model_id,
                response_model=response_model,
            )
        )

    def complete(self, request: Request) -> Response:
        types = self._types
        request_id = f"req-{uuid.uuid4().hex}"
        attempt_id = f"att-{uuid.uuid4().hex}"
        if self._cancelled():
            self._on_cancel(request_id)
            raise types.model_request_cancelled(request_id)
        _check_dspy_request(request, self._model_id, self._inference)

        if self._role == "task":
            resp_format = "json"
            raw_rf = request.config.response_format
            if (
                self._capabilities.supports_response_schema
                and isinstance(raw_rf, Mapping)
                and raw_rf.get("type") == "json_schema"
            ):
                resp_schema: Mapping[str, Any] | None = MappingProxyType(dict(raw_rf))
            else:
                resp_schema = None
            sample_id, candidate_id = types.call_ids.get()
            eff_candidate_id = candidate_id or self._candidate_id
        else:
            resp_format = "text"
            resp_schema = None
            sample_id = None
            eff_candidate_id = None

        model_request = types.model_request(
            model_id=self._model_id,
            messages=_translate_messages(request, types),
            inference=self._inference,
            response_format=resp_format,
            response_schema=resp_schema,
            run_id=self._run_id,
            request_id=request_id,
            phase=self._phase,
            role=self._role,
            candidate_id=eff_candidate_id,
            sample_id=sample_id,
            cancelled=self._cancelled,
        )
        started = time.monotonic()
        try:
            resp = self._gateway.complete(model_request)
        except types.model_request_cancelled as exc:
            self._on_cancel(getattr(exc, "request_id", None) or request_id)
            raise
        except types.model_gateway_error as exc:
            mono_elapsed = max(0.0, time.monotonic() - started)
            exc_usage = getattr(exc, "usage", None)
            exc_elapsed = getattr(exc, "elapsed_seconds", None)
            self._emit_attempt(
                request_id=request_id,
                attempt_id=attempt_id,
                outcome="error",
                usage=exc_usage if exc_usage is not None else types.token_usage(),
                elapsed_seconds=exc_elapsed if exc_elapsed is not None else mono_elapsed,
                attempt_count=getattr(exc, "attempt_count", 1),
                provider_request_id=getattr(exc, "provider_request_id", None),
                error_code=getattr(exc, "error_code", None),
                http_status=getattr(exc, "http_status", None),
            )
            if isinstance(exc, types.model_budget_exhausted_error):
                self._on_budget_exhausted(exc)  # type: ignore[arg-type]
            else:
                self._on_failure(exc)  # type: ignore[arg-type]
            raise
        except Exception as exc:
            mono_elapsed = max(0.0, time.monotonic() - started)
            self._emit_attempt(
                request_id=request_id,
                attempt_id=attempt_id,
                outcome="error",
                usage=types.token_usage(),
                elapsed_seconds=mono_elapsed,
                attempt_count=1,
                error_code=type(exc).__name__,
            )
            self._on_failure(exc)
            raise

        mono_elapsed = max(0.0, time.monotonic() - started)
        if not isinstance(resp, types.model_response):
            err = TypeError(
                f"ModelGateway.complete must return ModelResponse, got {type(resp).__name__}"
            )
            self._emit_attempt(
                request_id=request_id,
                attempt_id=attempt_id,
                outcome="error",
                usage=types.token_usage(),
                elapsed_seconds=mono_elapsed,
                attempt_count=1,
                error_code=type(err).__name__,
            )
            self._on_failure(err)
            raise err

        self._emit_attempt(
            request_id=request_id,
            attempt_id=attempt_id,
            outcome="ok",
            usage=resp.usage if resp.usage is not None else types.token_usage(),
            elapsed_seconds=(
                resp.elapsed_seconds if resp.elapsed_seconds is not None else mono_elapsed
            ),
            attempt_count=resp.attempt_count,
            provider_request_id=resp.provider_request_id,
            response_model=resp.response_model,
            http_status=resp.http_status,
        )
        return Response(
            id=resp.provider_request_id or request_id,
            model=resp.response_model or self._model_id,
            message=Message(role="assistant", parts=(TextPart(text=resp.text),)),
            finish_reason="stop",
            usage=_to_dspy_usage(resp.usage, types.usage_fields),
        )

    def close(self) -> None:
        return None


class _HostGatewayEngine:
    """Unbound bindable engine wrapping a host ``ModelGateway`` and validated capabilities."""

    supports_reasoning = True

    def __init__(
        self,
        gateway: Any,
        model_id: str,
        inference: InferenceSpec,
        capabilities: Any,
        types: _BridgeTypes,
        *,
        role: str = "task",
    ) -> None:
        self._gateway = gateway
        self._model_id = model_id
        self._inference = inference
        self._capabilities = capabilities
        self._types = types
        self._role = role
        use_schema = role == "task" and capabilities.supports_response_schema
        self.supports_response_schema = use_schema
        self.supported_params = (
            _SCHEMA_SUPPORTED_PARAMS if use_schema else _BASE_SUPPORTED_PARAMS
        )

    def complete(self, request: Request) -> Response:
        raise RuntimeError(
            "ModelGateway template LM is unbound; bind it to an ExecutionContext before calling"
        )

    def close(self) -> None:
        return None

    def bind(
        self,
        *,
        run_id: str,
        phase: str,
        role: str,
        candidate_id: str | None = None,
        cancelled: Callable[[], bool],
        on_cancel: Callable[[str], None],
        on_attempt: Callable[[Any], None],
        on_failure: Callable[[Exception], None],
        on_budget_exhausted: Callable[[Exception], None] | None = None,
    ) -> _BoundHostGatewayEngine:
        return _BoundHostGatewayEngine(
            gateway=self._gateway,
            model_id=self._model_id,
            inference=self._inference,
            capabilities=self._capabilities,
            types=self._types,
            run_id=run_id,
            phase=phase,
            role=role,
            candidate_id=candidate_id,
            cancelled=cancelled,
            on_cancel=on_cancel,
            on_attempt=on_attempt,
            on_failure=on_failure,
            on_budget_exhausted=on_budget_exhausted,
        )


def bind_lm(
    template: BaseLM,
    context: Any,
    *,
    phase: str,
    role: str,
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
        on_budget_exhausted=scope.record_budget_exhausted,
    )
    if not callable(getattr(backend, "complete", None)):
        raise TypeError("gateway bind(...) must return an engine implementing complete(Request)")
    return BaseLM.copy(template, engine=backend, cache=False, num_retries=0)
