"""Unit tests for logical request metering, attempt_count retries, cancellation, and scope isolation."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import dspy
import pytest
from dspy.utils.exceptions import LMUnexpectedError

from sprint.engine import (
    InferenceSpec,
    ModelCapabilities,
    ModelGatewayError,
    ModelRequest,
    ModelRequestCancelled,
    ModelResponse,
    TokenUsage,
)
from sprint.engine._runtime import (
    ExecutionCancelled,
    ExecutionContext,
    ExecutionControl,
    ExecutionFailed,
)
from sprint.engine.gateway import (
    AttemptLedger,
    AttemptRecord,
    TokenCount,
    _model_call_scope,
    create_template_lm,
    summarize_attempts,
)


class _ScriptedHostGateway:
    """In-memory ModelGateway returning scripted responses or errors."""

    def __init__(
        self,
        outcomes: list[ModelResponse | Exception],
        *,
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        self._outcomes = list(outcomes)
        self._caps = capabilities or ModelCapabilities(
            model_id="review-v1", supports_response_schema=True, revision="r1"
        )
        self._lock = threading.Lock()
        self.requests: list[ModelRequest] = []

    def describe(self, model_id: str) -> ModelCapabilities:
        return self._caps

    def complete(self, request: ModelRequest) -> ModelResponse:
        with self._lock:
            self.requests.append(request)
            if request.cancelled is not None and request.cancelled():
                raise ModelRequestCancelled(request.request_id)
            outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_logical_request_metering_aggregates_attempt_count_and_token_usage() -> None:
    gateway = _ScriptedHostGateway(
        [
            ModelResponse(
                text='{"label": "A"}',
                usage=TokenUsage(input_tokens=100, output_tokens=20, cache_read_tokens=40, reasoning_tokens=8),
                provider_request_id="prov-1",
                response_model="alias-v1",
                http_status=200,
                attempt_count=3,
                elapsed_seconds=0.25,
            ),
            ModelGatewayError(
                "quota exhausted",
                error_code="RATE_LIMIT",
                http_status=429,
                usage=TokenUsage(input_tokens=30, output_tokens=5),
                attempt_count=2,
                elapsed_seconds=0.1,
            ),
        ]
    )
    ctx = ExecutionContext(
        gateway=gateway,
        task_model_id="review-v1",
        task_inference=InferenceSpec(temperature=0.0),
        mode="evaluate",
    )
    prog = dspy.Predict("review -> label")
    ex = dspy.Example(sample_id="s1", review="great", label="A").with_inputs("review")

    pred = ctx.predict(prog, ex)
    assert pred.label == "A"

    with pytest.raises(LMUnexpectedError):
        ctx.predict(prog, ex)
    with pytest.raises(ExecutionFailed):
        ctx.check()

    stats = ctx.statistics()
    assert stats.task_requests == 2
    assert stats.reflection_requests == 0
    assert len(stats.attempts) == 2

    first, second = stats.attempts
    assert first.outcome == "ok"
    assert first.attempt_count == 3
    assert first.provider_request_id == "prov-1"
    assert first.response_model == "alias-v1"
    assert first.http_status == 200
    assert first.usage.input_tokens == 100
    assert first.usage.output_tokens == 20

    assert second.outcome == "error"
    assert second.error_code == "RATE_LIMIT"
    assert second.attempt_count == 2
    assert second.usage.input_tokens == 30
    assert second.usage.output_tokens == 5

    summary_map = summarize_attempts(stats.attempts)
    ok_summary = summary_map[("EVALUATING", "task", "alias-v1")]
    err_summary = summary_map[("EVALUATING", "task", "review-v1")]
    assert ok_summary.lm_call_count == 1
    assert ok_summary.attempt_count == 3
    assert ok_summary.retry_count == 2
    assert ok_summary.tokens["input_tokens"] == TokenCount(known_sum=100, reported_count=1)
    assert ok_summary.tokens["output_tokens"] == TokenCount(known_sum=20, reported_count=1)
    assert ok_summary.tokens["reasoning_tokens"] == TokenCount(known_sum=8, reported_count=1)
    assert err_summary.lm_call_count == 1
    assert err_summary.attempt_count == 2
    assert err_summary.retry_count == 1
    assert err_summary.tokens["input_tokens"] == TokenCount(known_sum=30, reported_count=1)
    assert err_summary.tokens["output_tokens"] == TokenCount(known_sum=5, reported_count=1)


def test_attempt_ledger_deduplicates_by_attempt_id() -> None:
    ledger = AttemptLedger()
    rec = AttemptRecord(
        run_id="r1",
        phase="EVALUATING",
        role="task",
        model="m1",
        request_id="req-1",
        attempt_id="req-1-a1",
        attempt_no=1,
        outcome="ok",
        usage=TokenUsage(input_tokens=10, output_tokens=2),
        elapsed_seconds=0.05,
        attempt_count=2,
    )
    ledger.record(rec)
    ledger.record(rec)  # duplicate delivery
    summary_map = ledger.summarize()
    summary = summary_map[("EVALUATING", "task", "m1")]
    assert summary.lm_call_count == 1
    assert summary.attempt_count == 2
    assert summary.retry_count == 1
    assert summary.tokens["input_tokens"] == TokenCount(known_sum=10, reported_count=1)


def test_cancellation_before_dispatch_skips_complete() -> None:
    gateway = _ScriptedHostGateway([ModelResponse(text='{"label": "A"}')])
    control = ExecutionControl("cancel-run")
    control.request_cancel()
    ctx = ExecutionContext(
        gateway=gateway,
        task_model_id="review-v1",
        control=control,
        mode="evaluate",
    )
    prog = dspy.Predict("review -> label")
    ex = dspy.Example(sample_id="s1", review="hi", label="A").with_inputs("review")
    with pytest.raises(ExecutionCancelled):
        ctx.predict(prog, ex)
    assert gateway.requests == []


def test_concurrent_calls_isolate_candidate_and_sample_scopes() -> None:
    gateway = _ScriptedHostGateway(
        [
            ModelResponse(
                text='{"label": "A"}',
                usage=TokenUsage(input_tokens=5, output_tokens=1),
            )
            for _ in range(4)
        ]
    )
    ctx = ExecutionContext(gateway=gateway, task_model_id="review-v1", mode="search")
    lm = ctx.task_lm

    from dspy.lm15 import Message, Request

    def worker(idx: int) -> None:
        with _model_call_scope(candidate_id=f"c-{idx}", sample_id=f"s-{idx}"):
            lm(Request(model="review-v1", messages=(Message.user(f"row-{idx}"),)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))

    stats = ctx.statistics()
    assert len(stats.attempts) == 4
    pairs = {(a.candidate_id, a.sample_id) for a in stats.attempts}
    assert pairs == {(f"c-{i}", f"s-{i}") for i in range(4)}


def test_create_template_lm_unbound_direct_call_rejected() -> None:
    from dspy.lm15 import Message, Request

    gateway = _ScriptedHostGateway([])
    lm = create_template_lm(gateway, "review-v1", InferenceSpec(), role="task")
    with pytest.raises(LMUnexpectedError, match="unbound"):
        lm(Request(model="review-v1", messages=(Message.user("hi"),)))
