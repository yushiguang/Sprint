"""Unit tests for built-in ModelGateway, OpenAI/Azure routing, and ModelProfile validation."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable
from typing import Any

import dspy
import pytest
from dspy._vendor.lm15.transports import TransportResponse
from dspy.utils.exceptions import LMError

from sprint.engine import ClassificationTask, Dataset, EvaluationPolicy, GEPAConfig, SprintEngine
from sprint.engine._contracts import ClassificationTarget, ModelProfile, _validate_predictor_options
from sprint.engine._lm15_gateway import rewrite_endpoint_url, sanitize_headers, sanitize_url
from sprint.engine._runtime import (
    ExecutionCancelled,
    ExecutionContext,
    ExecutionControl,
    ExecutionFailed,
)
from sprint.engine.gateway import (
    EndpointConfig,
    GatewayConfig,
    ModelCallExchange,
    ModelGateway,
)
from sprint.engine.program import (
    ClassificationJSONAdapter,
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
)
from sprint.engine.storage import MemoryTaskStorage


class _RecordingTransport:
    """Deterministic in-memory SyncTransport recording wire requests without network I/O."""

    def __init__(self, responder: Callable[[Any], tuple[int, list[tuple[str, str]], dict[str, Any]]]) -> None:
        self._responder = responder
        self.requests: list[Any] = []

    def stream(self, request: Any) -> TransportResponse:
        self.requests.append(request)
        status, headers, payload = self._responder(request)
        body = json.dumps(payload).encode("utf-8")
        return TransportResponse(
            status=status,
            reason="OK" if status < 400 else "ERROR",
            headers=headers,
            http_version="HTTP/1.1",
            chunks=iter((body,)),
            release=lambda _done: None,
        )


def _chat_ok_payload(model: str, label: str = "A") -> dict[str, Any]:
    return {
        "id": "chatcmpl-test-1",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps({"label": label})},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
    }


def _responses_ok_payload(model: str, label: str = "B") -> dict[str, Any]:
    return {
        "id": "resp-test-1",
        "object": "response",
        "model": model,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg-1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": json.dumps({"label": label})}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


def _header_map(headers: list[tuple[str, str]]) -> dict[str, str]:
    return {k.lower(): v for k, v in headers}


def test_openai_and_azure_internal_endpoint_routing() -> None:
    transport = _RecordingTransport(
        lambda req: (
            200,
            [("x-request-id", "gw-req-1"), ("content-type", "application/json")],
            _responses_ok_payload("gpt-4o-resp", "B")
            if "/responses" in req.url
            else _chat_ok_payload("gpt-4o-chat", "A"),
        )
    )

    secret_token = "sk-dynamic-bearer-token"
    # JWT-shaped credential verifies api-key header is NOT auto-promoted to Authorization: Bearer.
    jwt_like_azure_key = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig"

    resolver_calls: list[str] = []

    def _resolve(endpoint_id: str) -> EndpointConfig:
        resolver_calls.append(endpoint_id)
        if endpoint_id == "azure-no-version":
            return EndpointConfig(
                protocol="azure-openai",
                base_url="https://azure-proxy.example/api/v2",
                api_key=lambda: jwt_like_azure_key,
                path_mode="azure-deployment",
                api_version=None,
                auth_header="api-key",
                default_headers={"X-Tenant": "demo-tenant"},
                timeout=15.0,
                max_retries=1,
            )
        if endpoint_id == "azure-with-version":
            return EndpointConfig(
                protocol="azure-openai",
                base_url="https://azure-proxy.example/api/v2/",
                api_key=jwt_like_azure_key,
                path_mode="azure-deployment",
                api_version="2024-10-01",
                auth_header="api-key",
            )
        raise KeyError(endpoint_id)

    cfg = GatewayConfig(
        endpoints={
            "openai-chat-gw": EndpointConfig(
                protocol="openai-chat",
                base_url="https://openai-gateway.example/api/v3/",
                api_key=lambda: secret_token,
                path_mode="direct",
                auth_header="bearer",
                default_headers={"X-Caller": "sprint-test"},
                timeout=20.0,
                max_retries=2,
            ),
            "openai-resp-gw": EndpointConfig(
                protocol="openai-responses",
                base_url="https://openai-gateway.example/api/v3",
                api_key=secret_token,
                path_mode="direct",
                auth_header="bearer",
            ),
        },
        endpoint_resolver=_resolve,
        transport=transport,
    )

    # Secrets and headers are hidden from repr() (INV-015).
    ep_repr = repr(cfg.endpoints["openai-chat-gw"])
    assert secret_token not in ep_repr
    assert "X-Caller" not in ep_repr
    assert jwt_like_azure_key not in repr(cfg.resolve_endpoint("azure-no-version"))
    resolver_calls.clear()

    gateway = ModelGateway(cfg)
    prog = dspy.Predict("review -> label")
    example = dspy.Example(sample_id="s1", review="great", label="A").with_inputs("review")

    # 1. OpenAI Chat direct + bearer
    p_chat = ModelProfile(
        profile_id="p-chat",
        endpoint_id="openai-chat-gw",
        model="gpt-4o-chat",
        temperature=0.2,
        top_p=0.9,
        max_tokens=128,
        seed=7,
    )
    ctx_chat = ExecutionContext(gateway=gateway, task_profile=p_chat, task_adapter=dspy.JSONAdapter())
    assert ctx_chat.predict(prog, example).label == "A"
    req0 = transport.requests[0]
    assert req0.url == "https://openai-gateway.example/api/v3/chat/completions"
    hdrs0 = _header_map(req0.headers)
    assert hdrs0["authorization"] == f"Bearer {secret_token}"
    assert "api-key" not in hdrs0
    assert hdrs0["x-caller"] == "sprint-test"
    body0 = json.loads(req0.body.decode("utf-8"))
    assert body0["model"] == "gpt-4o-chat"
    assert body0["temperature"] == 0.2
    assert body0["top_p"] == 0.9
    assert body0["max_completion_tokens"] == 128
    assert body0["seed"] == 7

    # 2. OpenAI Responses direct + bearer
    p_resp = ModelProfile(
        profile_id="p-resp",
        endpoint_id="openai-resp-gw",
        model="gpt-4o-resp",
        max_tokens=64,
    )
    ctx_resp = ExecutionContext(gateway=gateway, task_profile=p_resp, task_adapter=dspy.JSONAdapter())
    assert ctx_resp.predict(prog, example).label == "B"
    req1 = transport.requests[1]
    assert req1.url == "https://openai-gateway.example/api/v3/responses"
    assert _header_map(req1.headers)["authorization"] == f"Bearer {secret_token}"

    # 3. Dynamic Azure deployment route with api_version=None and api-key header
    p_az1 = ModelProfile(
        profile_id="p-az1",
        endpoint_id="azure-no-version",
        model="gpt-4o/internal",
    )
    ctx_az1 = ExecutionContext(gateway=gateway, task_profile=p_az1, task_adapter=dspy.JSONAdapter())
    assert resolver_calls == []  # Lazy: resolver not called until outbound call
    assert ctx_az1.predict(prog, example).label == "A"
    assert resolver_calls == ["azure-no-version"]
    req2 = transport.requests[2]
    assert (
        req2.url
        == "https://azure-proxy.example/api/v2/openai/deployments/gpt-4o%2Finternal/chat/completions"
    )
    assert "api-version" not in req2.url
    hdrs2 = _header_map(req2.headers)
    assert hdrs2["api-key"] == jwt_like_azure_key
    assert "authorization" not in hdrs2
    assert hdrs2["x-tenant"] == "demo-tenant"

    # 4. Dynamic Azure deployment route with explicit api_version
    p_az2 = ModelProfile(
        profile_id="p-az2",
        endpoint_id="azure-with-version",
        model="gpt-4o-deploy",
    )
    ctx_az2 = ExecutionContext(gateway=gateway, task_profile=p_az2, task_adapter=dspy.JSONAdapter())
    assert ctx_az2.predict(prog, example).label == "A"
    req3 = transport.requests[3]
    parsed3 = urllib.parse.urlsplit(req3.url)
    assert parsed3.path == "/api/v2/openai/deployments/gpt-4o-deploy/chat/completions"
    assert urllib.parse.parse_qs(parsed3.query) == {"api-version": ["2024-10-01"]}
    assert _header_map(req3.headers)["api-key"] == jwt_like_azure_key

    # 5. Missing endpoint reported cleanly by preflight validation
    missing_profile = ModelProfile(
        profile_id="p-missing",
        endpoint_id="missing-ep",
        model="gpt-4o-mini",
    )
    errs = gateway.validate_profile(missing_profile)
    assert len(errs) == 1
    assert "missing-ep" in errs[0]
    assert gateway.has_endpoint("missing-ep") is False
    assert gateway.has_endpoint("openai-chat-gw") is True

    # 6. Helper sanitization checks
    assert rewrite_endpoint_url(
        "https://azure-proxy.example/api/v2/responses",
        model="my-deploy",
        path_mode="azure-deployment",
        api_version="2025-01-01",
    ) == "https://azure-proxy.example/api/v2/openai/deployments/my-deploy/responses?api-version=2025-01-01"
    cleaned_hdrs = sanitize_headers(
        {
            "Authorization": "Bearer secret",
            "api-key": "az-secret",
            "X-API-Key": "x-secret",
            "Cookie": "sid=123",
            "Set-Cookie": "sid=456",
            "X-Custom-Token": "tok",
            "X-Trace-Id": "keep-me",
            "Content-Type": "application/json",
        }
    )
    assert dict(cleaned_hdrs) == {"X-Trace-Id": "keep-me", "Content-Type": "application/json"}
    assert (
        sanitize_url(
            "https://azure-proxy.example/api/v2/chat/completions?api-version=2024-10-01&api-key=secret&token=xyz"
        )
        == "https://azure-proxy.example/api/v2/chat/completions?api-version=2024-10-01"
    )

    # 7. Direct ModelCallExchange construction also sanitizes unconditionally
    exchange = ModelCallExchange(
        run_id="r1",
        phase="EVALUATING",
        role="task",
        endpoint_id="openai-chat-gw",
        model="gpt-4o-chat",
        request_id="req-1",
        attempt_id="att-1",
        attempt_no=1,
        method="POST",
        url="https://openai-gateway.example/api/v3/chat/completions?token=leak",
        request_headers={"Authorization": "Bearer leak", "Content-Type": "application/json"},
        request_body="{}",
        response_status=200,
        response_headers={"Set-Cookie": "s=1", "x-request-id": "prov-1"},
        response_body="{}",
        usage=dspy.lm15.Usage(),
        elapsed_seconds=0.01,
        outcome="ok",
    )
    assert "Authorization" not in exchange.request_headers
    assert "Set-Cookie" not in exchange.response_headers
    assert "token=" not in exchange.url


def test_model_profile_registry_rejects_secrets_and_urls() -> None:
    # URLs forbidden in endpoint_id and model
    with pytest.raises(ValueError, match="URL"):
        ModelProfile(profile_id="p1", endpoint_id="https://openai-gateway.example/api/v3", model="m")
    with pytest.raises(ValueError, match="URL"):
        ModelProfile(profile_id="p1", endpoint_id="ep1", model="https://openai-gateway.example/m")

    # Secret / credential / routing keys forbidden in extra_options (top-level & nested)
    for bad_opts in (
        {"api_key": "sk-secret"},
        {"base_url": "https://openai-gateway.example"},
        {"headers": {"X-Test": "1"}},
        {"nested": {"auth_token": "tok"}},
        {"cookie": "sid=abc"},
    ):
        with pytest.raises(ValueError):
            ModelProfile(profile_id="p1", endpoint_id="ep1", model="gpt-4o-mini", extra_options=bad_opts)

    # Live dspy.Module and BaseLM forbidden in extra_options
    with pytest.raises(TypeError, match="Live model or module"):
        ModelProfile(
            profile_id="p1",
            endpoint_id="ep1",
            model="gpt-4o-mini",
            extra_options={"predictor": dspy.Predict("a -> b")},
        )
    with pytest.raises(TypeError, match="Live model or module"):
        ModelProfile(
            profile_id="p1",
            endpoint_id="ep1",
            model="gpt-4o-mini",
            extra_options={"backend": dspy.LM("openai/gpt-4o-mini", cache=False)},
        )

    # Fingerprint excludes profile_id and changes on behavioral field changes
    p_a = ModelProfile(profile_id="alpha", endpoint_id="ep1", model="gpt-4o-mini", temperature=0.0)
    p_b = ModelProfile(profile_id="beta", endpoint_id="ep1", model="gpt-4o-mini", temperature=0.0)
    p_c = ModelProfile(profile_id="alpha", endpoint_id="ep1", model="gpt-4o-mini", temperature=0.7)
    assert p_a.model_fingerprint == p_b.model_fingerprint
    assert p_a.model_fingerprint != p_c.model_fingerprint

    # Reserved overrides must now fail before even registering an asset.
    gw = ModelGateway(
        GatewayConfig(
            endpoints={
                "ep1": EndpointConfig(
                    protocol="openai-chat",
                    base_url="https://openai-gateway.example/api/v3",
                )
            }
        )
    )
    with pytest.raises(ValueError, match="reserved"):
        ModelProfile("bad-kw", "ep1", "gpt-4o-mini", extra_options={"num_retries": 9})
    assert any("ModelProfile" in err for err in gw.validate_profile("not-a-profile"))  # type: ignore[arg-type]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("protocol", ["openai-chat", "openai-responses", "azure-openai"])
def test_profile_wire_contract_and_strict_schema(protocol, dynamic):
    azure = protocol == "azure-openai"
    responses = protocol == "openai-responses"
    ep = EndpointConfig(
        protocol, "https://proxy.example/v1", api_key="synthetic",
        auth_header="api-key" if azure else "bearer",
        path_mode="azure-deployment" if azure else "direct",
        api_version="2025-01-01" if azure else None,
        default_headers={"X-Private": "SECRET_REQUEST_HEADER"},
    )
    transport = _RecordingTransport(lambda req: (
        200, [("X-Private", "SECRET_RESPONSE_HEADER"), ("x-request-id", "req-test")],
        _responses_ok_payload("alias") if responses else _chat_ok_payload("alias"),
    ))
    cfg = GatewayConfig(
        endpoints={} if dynamic else {"ep": ep},
        endpoint_resolver=(lambda _: ep) if dynamic else None,
        transport=transport,
    )
    traces = []
    gateway = ModelGateway(cfg, trace_sink=traces.append)
    profile = ModelProfile(
        "profile", "ep", "model/deploy", temperature=0.25, top_p=0.8,
        max_tokens=72, reasoning_effort="low", adapter_strategy="json",
        seed=None if responses else 42,
        extra_options={} if responses else {"presence_penalty": 0.25, "stop": ["END"]},
    )
    target = ClassificationTarget("status", ("A", "B"))
    prog = ClassificationProgramBuilder.build(ClassificationProgramSpec(
        instructions="Choose.", inputs=(InputSpec("review", str),), target=target,
        enable_rationale_output=True, enable_confidence_output=True,
    ))
    ctx = ExecutionContext(
        gateway=gateway, task_profile=profile,
        task_adapter=ClassificationJSONAdapter.for_program(prog, (target,)),
    )
    assert gateway.validate_profile(profile) == ()
    assert not transport.requests
    ctx.predict(prog, dspy.Example(review="SYNTHETIC_PROMPT").with_inputs("review"))
    assert ctx.task_lm.model_type == ("responses" if responses else "chat")
    req, = transport.requests
    assert req.method == "POST"
    expected_path = "/responses" if responses else "/chat/completions"
    if azure:
        expected_path = "/openai/deployments/model%2Fdeploy/chat/completions?api-version=2025-01-01"
    assert req.url == ep.base_url + expected_path
    hdrs = _header_map(req.headers)
    assert hdrs.get("api-key") == ("synthetic" if azure else None)
    assert hdrs.get("authorization") == (None if azure else "Bearer synthetic")
    body = json.loads(req.body)
    assert body["model"] == profile.model
    assert (body["temperature"], body["top_p"]) == (0.25, 0.8)
    if responses:
        assert body["max_output_tokens"] == 72
        assert body["reasoning"]["effort"] == "low"
        fmt = body["text"]["format"]
    else:
        assert body["max_completion_tokens"] == 72
        assert body["reasoning_effort"] == "low"
        assert (body["seed"], body["stop"], body["presence_penalty"]) == (42, ["END"], 0.25)
        fmt = body["response_format"]["json_schema"]
    assert fmt["strict"] is True
    schema = fmt["schema"]
    assert schema["required"] == ["rationale", "label", "confidence"]
    assert schema["additionalProperties"] is False
    assert all("default" not in prop for prop in schema["properties"].values())
    assert "SECRET_" not in repr(traces)
    assert "SYNTHETIC_PROMPT" in traces[0].request_body
    assert "SYNTHETIC_PROMPT" not in repr(ctx.statistics())


def test_trace_allows_only_routing_and_known_metadata():
    url = "https://user:MARKER@proxy.example:8443/v1/responses?api-version=2025-01-01&custom=MARKER#MARKER"
    assert sanitize_url(url) == "https://proxy.example:8443/v1/responses?api-version=2025-01-01"
    assert sanitize_url("https://u:MARKER@proxy.example/v1#MARKER") == "https://proxy.example/v1"
    headers = {"X-Anything": "MARKER", "Private": "MARKER", "X-Trace-ID": "trace"}
    assert dict(sanitize_headers(headers)) == {"X-Trace-ID": "trace"}


@pytest.mark.parametrize("kwargs", [
    {"profile_id": "https://proxy.example"}, {"profile_id": "//proxy.example"},
    {"model": "model?token=example"}, {"temperature": 2.1},
    {"reasoning_effort": "sometimes"}, {"adapter_strategy": "untrusted"},
    {"extra_options": {"arbitrary": 0}}, {"extra_options": {"temperature": 0}},
    {"extra_options": {"model_type": "chat"}}, {"extra_options": {"n": 2}},
    {"extra_options": {"response_format": {"type": "json_object"}}},
    {"extra_options": {"presence_penalty": True}}, {"extra_options": {"stop": [""]}},
])
def test_reject_invalid_profile_before_registration(kwargs):
    with pytest.raises(ValueError):
        ModelProfile(**({"profile_id": "profile", "endpoint_id": "ep", "model": "m"} | kwargs))


def test_canonical_profile_behavior_and_protocol_capabilities():
    base = ModelProfile("a", "ep", "m", temperature=-0.0, extra_options={"presence_penalty": 1})
    same = ModelProfile("b", "ep", "m", temperature=0, adapter_strategy="json",
                        extra_options={"presence_penalty": 1.0})
    assert base.model_fingerprint == same.model_fingerprint
    assert ModelProfile("a", "ep", "m", reasoning_effort="none").model_fingerprint == (
        ModelProfile("b", "ep", "m", reasoning_effort="off").model_fingerprint
    )
    gw = ModelGateway(GatewayConfig(endpoints={"ep": EndpointConfig(
        "openai-responses", "https://proxy.example/v1", api_key="synthetic"
    )}))
    assert gw.validate_profile(ModelProfile("task", "ep", "m")) == ()
    for profile in (base, ModelProfile("reflection", "ep", "m", seed=7),
                    ModelProfile("stop", "ep", "m", extra_options={"stop": ["end"]})):
        assert gw.validate_profile(profile)
        with pytest.raises(ValueError):
            gw.create_template_lm(profile)


@pytest.mark.parametrize("config", [
    {"cache": True}, {"n": 2}, {"response_format": {"type": "json_object"}},
    {"num_retries": 1}, {"temperature": 0}, {"max_output_tokens": 7},
])
def test_predictor_controls_are_rejected_before_dspy_normalization(config):
    with pytest.raises(ValueError, match="override"):
        _validate_predictor_options(config)


def test_predictor_cannot_override_profile_on_wire():
    ep = EndpointConfig("openai-chat", "https://proxy.example/v1", api_key="synthetic")
    transport = _RecordingTransport(lambda req: (200, [], _chat_ok_payload("alias")))
    ctx = ExecutionContext(
        gateway=GatewayConfig(endpoints={"ep": ep}, transport=transport),
        task_profile=ModelProfile("a", "ep", "m", temperature=0.4),
    )
    with pytest.raises(LMError, match="override"):
        ctx.predict(dspy.Predict("review -> label", temperature=0.8),
                    dspy.Example(review="test").with_inputs("review"))
    assert not transport.requests
    assert not ctx.statistics().attempts
    assert ctx.statistics().task_requests == 0


def test_resolved_protocol_is_pinned_and_credentials_are_lazy():
    resolved = []
    credentials = []

    def resolve(endpoint_id: str) -> EndpointConfig:
        resolved.append(endpoint_id)
        return EndpointConfig(
            "openai-responses" if len(resolved) == 1 else "openai-chat",
            "https://proxy.example/v1",
            api_key=lambda: credentials.append("called") or "synthetic",
        )

    transport = _RecordingTransport(lambda req: (200, [], _responses_ok_payload("alias")))
    ctx = ExecutionContext(
        gateway=GatewayConfig(endpoint_resolver=resolve, transport=transport),
        task_profile=ModelProfile("p", "ep", "m"),
    )
    assert ctx.task_lm.model_type == "responses"
    assert credentials == []
    ctx.predict(dspy.Predict("review -> label"), dspy.Example(review="ok").with_inputs("review"))
    assert resolved == ["ep"] and credentials == ["called"]
    assert transport.requests[0].url.endswith("/responses")


def test_response_metadata_does_not_copy_arbitrary_text_to_attempts():
    transport = _RecordingTransport(lambda req: (
        200, [("x-request-id", "unsuitable SECRET_METADATA")],
        _chat_ok_payload("https://example.invalid/?token=SECRET_METADATA"),
    ))
    endpoint = EndpointConfig("openai-chat", "https://proxy.example/v1", api_key="synthetic")
    ctx = ExecutionContext(
        gateway=GatewayConfig(endpoints={"ep": endpoint}, transport=transport),
        task_profile=ModelProfile("p", "ep", "request-model"),
    )
    ctx.task_lm("synthetic")
    attempt, = ctx.statistics().attempts
    assert (attempt.model, attempt.response_model) == ("request-model", None)
    assert "SECRET_METADATA" not in repr(attempt)


@pytest.mark.parametrize("protocol", ["openai-chat", "openai-responses", "azure-openai"])
@pytest.mark.parametrize("suffix", ["?api-version=2026-01-01", "#fragment", "?", "#"])
def test_base_url_cannot_swallow_the_provider_route(protocol, suffix):
    with pytest.raises(ValueError, match="base_url"):
        EndpointConfig(protocol, "https://proxy.example/v1" + suffix, api_key="synthetic")


def test_for_run_pins_routes_once_but_checks_each_profile():
    resolutions, credentials, traces = [], [], []

    def resolve(endpoint_id: str) -> EndpointConfig:
        resolutions.append(endpoint_id)
        return EndpointConfig(
            "openai-responses" if len(resolutions) == 1 else "openai-chat",
            "https://proxy.example/v1", api_key=lambda: credentials.append(1) or "synthetic",
        )

    transport = _RecordingTransport(lambda req: (200, [], _responses_ok_payload("alias")))
    original = ModelGateway(
        GatewayConfig(endpoint_resolver=resolve, transport=transport), trace_sink=traces.append,
    )
    task = ModelProfile("task", "ep", "m")
    reflection = ModelProfile("reflection", "ep", "r")
    pinned = original._for_run(task, reflection)
    assert pinned.config.endpoint_resolver is None
    assert pinned.config.transport is transport and pinned.trace_sink is original.trace_sink
    assert pinned.validate_profile(reflection) == ()
    assert pinned.create_template_lm(task).model_type == "responses"
    assert resolutions == ["ep"] and credentials == []
    ctx = ExecutionContext(gateway=pinned, task_profile=task, reflection_profile=reflection)
    ctx.task_lm("one")
    ctx.reflection_lm("two")
    assert resolutions == ["ep"] and len(credentials) == 2
    assert [exchange.role for exchange in traces] == ["task", "reflection"]
    assert all(req.url.endswith("/responses") for req in transport.requests)
    resolutions.clear()
    with pytest.raises(ValueError, match="seed"):
        original._for_run(task, ModelProfile("invalid", "ep", "other", seed=7))
    assert resolutions == ["ep"] and len(credentials) == 2


def test_cancel_during_credential_resolution_intercepts_before_transport():
    control = ExecutionControl("before-send")
    cancellations, traces = [], []

    def credential():
        cancellations.append(control.request_cancel())
        return "synthetic"

    transport = _RecordingTransport(lambda req: (200, [], _chat_ok_payload("alias")))
    endpoint = EndpointConfig("openai-chat", "https://proxy.example/v1", api_key=credential)
    ctx = ExecutionContext(
        gateway=GatewayConfig(endpoints={"ep": endpoint}, transport=transport),
        task_profile=ModelProfile("p", "ep", "m"), control=control, trace_sink=traces.append,
    )
    with pytest.raises(ExecutionCancelled):
        ctx.predict(dspy.Predict("review -> label"), dspy.Example(review="ok").with_inputs("review"))
    with pytest.raises(ExecutionCancelled):
        ctx.check()
    assert cancellations == [True]
    assert not transport.requests and not traces
    assert not ctx.statistics().attempts and ctx.statistics().task_requests == 0


@pytest.mark.parametrize("status", [
    "cancelled", "queued", "in_progress", "failed", "incomplete", "unknown", None,
])
def test_unfinished_responses_are_model_failures_even_with_http_200(status):
    payload = _responses_ok_payload("returned-alias")
    payload.update(status=status, error=None)
    if status != "incomplete":
        payload["output"] = []
    else:
        payload["incomplete_details"] = {"reason": "max_output_tokens"}
    traces = []
    transport = _RecordingTransport(lambda req: (200, [], payload))
    endpoint = EndpointConfig("openai-responses", "https://proxy.example/v1", api_key="synthetic")
    prog = dspy.Predict("review -> label")
    target = ClassificationTarget("status", ("A", "B"))
    ctx = ExecutionContext(
        gateway=GatewayConfig(endpoints={"ep": endpoint}, transport=transport),
        task_profile=ModelProfile("p", "ep", "requested"),
        task_adapter=ClassificationJSONAdapter.for_program(prog, (target,)), trace_sink=traces.append,
    )
    with pytest.raises(LMError):
        ctx.predict(prog, dspy.Example(review="ok").with_inputs("review"))
    with pytest.raises(ExecutionFailed) as error:
        ctx.check()
    assert error.value.code == "MODEL"
    attempt, = ctx.statistics().attempts
    trace, = traces
    assert len(transport.requests) == 1
    assert attempt.outcome == trace.outcome == "error" and attempt.http_status == 200
    assert attempt.usage == trace.usage == dspy.lm15.Usage(input_tokens=10, output_tokens=5)
    assert attempt.model == "requested" and attempt.response_model == "returned-alias"


@pytest.mark.parametrize("omit_status", [False, True])
def test_complete_responses_with_invalid_label_are_still_scored(omit_status):
    payload = _responses_ok_payload("alias", label="outside")
    if omit_status:
        del payload["status"]
    transport = _RecordingTransport(lambda req: (200, [], payload))
    endpoint = EndpointConfig("openai-responses", "https://proxy.example/v1", api_key="synthetic")
    prog = dspy.Predict("review -> label")
    target = ClassificationTarget("status", ("A", "B"))
    ctx = ExecutionContext(
        gateway=GatewayConfig(endpoints={"ep": endpoint}, transport=transport),
        task_profile=ModelProfile("p", "ep", "requested"),
        task_adapter=ClassificationJSONAdapter.for_program(prog, (target,)),
    )
    pred = ctx.predict(prog, dspy.Example(review="ok").with_inputs("review"))
    assert pred.output_status == "INVALID_LABEL"
    assert ctx.statistics().attempts[0].outcome == "ok"


def test_failed_responses_operation_cannot_be_reused_as_validation():
    payload = {**_responses_ok_payload("alias"), "status": "failed", "error": None, "output": []}
    transport = _RecordingTransport(lambda req: (200, [], payload))
    endpoint = EndpointConfig("openai-responses", "https://proxy.example/v1", api_key="synthetic")
    engine = SprintEngine(
        storage=MemoryTaskStorage(),
        gateway=GatewayConfig(endpoints={"ep": endpoint}, transport=transport),
    )
    definition = ClassificationTask(
        program=dspy.Predict("review -> label"),
        targets=(ClassificationTarget("status", ("A", "B")),),
        dataset=Dataset(
            train=[dspy.Example(sample_id="train", review="one", label="A").with_inputs("review")],
            validation=[dspy.Example(sample_id="val", review="two", label="B").with_inputs("review")],
            version="v1",
        ),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1, use_merge=False),
    )
    handle = engine.tasks.create(definition)
    program = handle.programs.create(
        handle.definition.seed_spec_id, ModelProfile("p", "ep", "m")
    )
    handle = handle.refresh()
    with pytest.raises(ExecutionFailed) as failure:
        handle.evaluate(program.program_id, split="validation").execute(
            control=ExecutionControl("failed")
        )
    assert failure.value.code == "MODEL" and not failure.value.partial.completed_reports
    handle = handle.refresh()
    assert not handle.optimize(program.program_id, baseline_evaluation="failed").ok
    auto = handle.optimize(program.program_id)
    assert auto.ok and not auto.baseline_reuse.reused
    assert len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["openai-chat", "openai-responses", "azure-openai"])
def test_response_alias_is_never_invented_from_request(protocol):
    payload = _responses_ok_payload("alias") if protocol == "openai-responses" else _chat_ok_payload("alias")
    del payload["model"]
    transport = _RecordingTransport(lambda req: (200, [], payload))
    endpoint = EndpointConfig(protocol, "https://proxy.example/v1", api_key="synthetic")
    traces = []
    ctx = ExecutionContext(
        gateway=GatewayConfig(endpoints={"ep": endpoint}, transport=transport),
        task_profile=ModelProfile("p", "ep", "requested"), trace_sink=traces.append,
    )
    ctx.task_lm("test")
    attempt, = ctx.statistics().attempts
    assert attempt.model == traces[0].model == "requested"
    assert attempt.response_model is None and traces[0].response_model is None
