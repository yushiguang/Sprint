"""Unit tests for built-in ModelGateway, OpenAI/Azure routing, and ModelProfile validation."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable
from typing import Any

import dspy
import pytest
from dspy._vendor.lm15.transports import TransportResponse

from sprint.engine._contracts import ModelProfile
from sprint.engine._lm15_gateway import rewrite_endpoint_url, sanitize_headers, sanitize_url
from sprint.engine._runtime import ExecutionContext
from sprint.engine.gateway import (
    EndpointConfig,
    GatewayConfig,
    ModelCallExchange,
    ModelGateway,
)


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

    # Gateway rejects reserved LM kwargs during preflight validation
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
    reserved_profile = ModelProfile(
        profile_id="bad-kw",
        endpoint_id="ep1",
        model="gpt-4o-mini",
        extra_options={"num_retries": 9},
    )
    errs = gw.validate_profile(reserved_profile)
    assert any("reserved" in err for err in errs)
    assert any("ModelProfile" in err for err in gw.validate_profile("not-a-profile"))  # type: ignore[arg-type]
