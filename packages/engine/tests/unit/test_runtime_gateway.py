"""Unit tests for gateway binding, attempt deduplication (including failures), and scope isolation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import dspy
import pytest
from dspy.lm15 import Message, RateLimitError, Request, Response, Usage
from dspy.utils.exceptions import LMError

from classification_engine._runtime import (
    ExecutionCancelled,
    ExecutionContext,
    ExecutionControl,
    ExecutionFailed,
)
from classification_engine.gateway import (
    AttemptLedger,
    AttemptRecord,
    ModelRequestCancelled,
    TokenCount,
    bind_lm,
    is_bindable_engine,
    summarize_attempts,
)


class _ScriptedGateway:
    """Fake bindable GatewayEngine recording bindings, retries, failures, and cancellations."""

    supports_response_schema = True
    supports_reasoning = True
    supported_params = frozenset({"temperature", "max_tokens"})

    def __init__(self, plans: list[list[dict[str, Any]]]) -> None:
        self._plans = iter(plans)
        self.bindings: list[dict[str, Any]] = []
        self.req_counter = 0

    def complete(self, request: Request) -> Response:
        raise AssertionError("unbound gateway template must not be called directly")

    def bind(
        self,
        *,
        run_id: str,
        phase: Any,
        role: Any,
        candidate_id: str | None = None,
        cancelled: Callable[[], bool],
        on_cancel: Callable[[str], None],
        on_attempt: Callable[[AttemptRecord], None],
        on_failure: Callable[[Exception], None],
    ) -> Any:
        binding_info = {
            "run_id": run_id,
            "phase": phase,
            "role": role,
            "candidate_id": candidate_id,
            "cancelled": cancelled,
            "on_cancel": on_cancel,
            "on_attempt": on_attempt,
            "on_failure": on_failure,
        }
        self.bindings.append(binding_info)
        gateway = self

        class _Bound:
            supports_response_schema = gateway.supports_response_schema
            supports_reasoning = gateway.supports_reasoning
            supported_params = gateway.supported_params

            def complete(self, request: Request) -> Response:
                gateway.req_counter += 1
                request_id = f"gw-req-{gateway.req_counter}"
                if cancelled():
                    on_cancel(request_id)
                    raise ModelRequestCancelled(request_id)

                steps = next(gateway._plans)
                last_exc: Exception | None = None
                for step in steps:
                    if step.get("check_cancel") and cancelled():
                        on_cancel(request_id)
                        raise ModelRequestCancelled(request_id)
                    attempt_no = step["attempt_no"]
                    attempt_id = step.get("attempt_id", f"{request_id}-a{attempt_no}")
                    rec = AttemptRecord(
                        run_id=run_id,
                        phase=phase,
                        role=role,
                        model=request.model,
                        request_id=request_id,
                        attempt_id=attempt_id,
                        attempt_no=attempt_no,
                        outcome=step["outcome"],
                        usage=step.get("usage", Usage()),
                        elapsed_seconds=step.get("elapsed", 0.05),
                        candidate_id=candidate_id,
                        error_code=step.get("error_code"),
                    )
                    on_attempt(rec)
                    if step.get("duplicate_delivery"):
                        on_attempt(rec)
                    if step["outcome"] == "ok":
                        return Response(
                            id=f"prov-{attempt_id}",
                            model=request.model,
                            message=Message.assistant(step["text"]),
                            finish_reason="stop",
                            usage=rec.usage,
                        )
                    last_exc = step["error"]

                assert last_exc is not None
                on_failure(last_exc)
                raise last_exc

        return _Bound()


def _row(sample_id: str, text: str) -> dspy.Example:
    return dspy.Example(sample_id=sample_id, review=text, label="A").with_inputs("review")


def test_gateway_bind_retries_duplicate_and_failed_attempt_usage() -> None:
    gateway = _ScriptedGateway(
        plans=[
            # Call 1: attempt 1 fails with partial usage (duplicated delivery!),
            # attempt 2 times out with unknown usage, attempt 3 succeeds
            [
                {
                    "attempt_no": 1,
                    "outcome": "error",
                    "usage": Usage(input_tokens=50, output_tokens=0, reasoning_tokens=0),
                    "error": RateLimitError("rate limited", retry_after=0),
                    "error_code": "RATE_LIMIT",
                    "duplicate_delivery": True,
                },
                {
                    "attempt_no": 2,
                    "outcome": "unknown",
                    "usage": Usage(),
                    "error": TimeoutError("socket timeout"),
                    "error_code": "TIMEOUT",
                },
                {
                    "attempt_no": 3,
                    "outcome": "ok",
                    "usage": Usage(
                        input_tokens=100,
                        output_tokens=20,
                        cache_read_tokens=40,
                        reasoning_tokens=8,
                    ),
                    "text": '{"label": "A"}',
                },
            ],
            # Call 2: exhausts retries and fails fatally, still accounting failed attempt usage
            [
                {
                    "attempt_no": 1,
                    "outcome": "error",
                    "usage": Usage(input_tokens=30, output_tokens=5),
                    "error": RateLimitError("quota exhausted", retry_after=0),
                    "error_code": "RATE_LIMIT",
                },
            ],
        ]
    )
    assert is_bindable_engine(gateway) is True

    template = dspy.LM("offline/review-v1", engine=gateway, cache=True, num_retries=3)
    ctx = ExecutionContext(
        task_lm=template,
        task_adapter=dspy.JSONAdapter(),
        mode="evaluate",
    )

    # Lazy: bind() not invoked until task_lm is accessed
    assert gateway.bindings == []

    bound = ctx.task_lm
    assert len(gateway.bindings) == 1
    assert gateway.bindings[0]["run_id"] == ctx.run_id
    assert gateway.bindings[0]["phase"] == "EVALUATING"
    assert gateway.bindings[0]["role"] == "task"

    # Original template untouched; bound copy enforces cache=False, num_retries=0 and preserves caps
    assert template.engine is gateway
    assert template.cache is True
    assert template.num_retries == 3
    assert bound.cache is False
    assert bound.num_retries == 0
    assert bound.supports_response_schema is True
    assert bound.supports_reasoning is True
    assert bound.supported_params == {"temperature", "max_tokens"}

    prog = dspy.Predict("review -> label")
    pred = ctx.predict(prog, _row("s1", "good book"))
    assert pred.label == "A"

    # Second call fails after recording failed attempt + on_failure
    with pytest.raises(LMError) as call2_exc:
        ctx.predict(prog, _row("s2", "second book"))

    stats = ctx.statistics()
    assert stats.task_requests == 2
    assert stats.reflection_requests == 0
    # 3 unique attempts for call 1 (duplicate ignored) + 1 failed attempt for call 2 = 4 attempts
    assert len(stats.attempts) == 4

    summary = summarize_attempts(stats.attempts)
    group = summary[("EVALUATING", "task", "offline/review-v1")]
    assert group.lm_call_count == 2
    assert group.attempt_count == 4
    assert group.retry_count == 2
    assert dict(group.outcomes) == {"ok": 1, "error": 2, "unknown": 1}
    # input_tokens reported on 3/4 attempts (50 + 100 + 30 = 180; unknown attempt excluded)
    assert group.tokens["input_tokens"] == TokenCount(known_sum=180, reported_count=3)
    # output_tokens reported on 3/4 attempts (0 + 20 + 5 = 25)
    assert group.tokens["output_tokens"] == TokenCount(known_sum=25, reported_count=3)
    # total_tokens reported on 3/4 attempts (50 + 120 + 35 = 205)
    assert group.tokens["total_tokens"] == TokenCount(known_sum=205, reported_count=3)
    # cache_read_tokens reported on 1/4 attempts (40)
    assert group.tokens["cache_read_tokens"] == TokenCount(known_sum=40, reported_count=1)
    # reasoning_tokens reported on 2/4 attempts (0 + 8 = 8)
    assert group.tokens["reasoning_tokens"] == TokenCount(known_sum=8, reported_count=2)

    # Fatal model error takes precedence even if cancel arrives before fail()
    ctx.control.request_cancel()
    wrapped = ctx.fail(call2_exc.value)
    assert isinstance(wrapped, ExecutionFailed)
    assert wrapped.code == "MODEL"
    assert wrapped.partial.runtime_statistics.task_requests == 2


def test_attempt_ledger_dedup_and_conflict_detection() -> None:
    ledger = AttemptLedger(run_id="r-1")
    a1 = AttemptRecord(
        run_id="r-1",
        phase="SEARCHING",
        role="task",
        model="m1",
        request_id="req-1",
        attempt_id="att-1",
        attempt_no=1,
        outcome="ok",
        usage=Usage(input_tokens=10, output_tokens=5),
        elapsed_seconds=0.1,
    )
    assert ledger.record(a1) is True
    assert ledger.record(a1) is False  # Identical duplicate ignored
    assert ledger.accounting_complete is True
    assert len(ledger.snapshot()) == 1

    conflicting = AttemptRecord(
        run_id="r-1",
        phase="SEARCHING",
        role="task",
        model="m1",
        request_id="req-1",
        attempt_id="att-1",
        attempt_no=1,
        outcome="ok",
        usage=Usage(input_tokens=99, output_tokens=5),
        elapsed_seconds=0.1,
    )
    with pytest.raises(ValueError, match="conflicting duplicate attempt"):
        ledger.record(conflicting)

    # Original record preserved, accounting marked incomplete
    assert ledger.snapshot() == (a1,)
    assert ledger.accounting_complete is False
    assert len(ledger.conflicts) == 1

    # Wrong run_id rejected
    wrong_run = AttemptRecord(
        run_id="other-run",
        phase="SEARCHING",
        role="task",
        model="m1",
        request_id="req-2",
        attempt_id="att-2",
        attempt_no=1,
        outcome="error",
        usage=Usage(),
        elapsed_seconds=0.05,
    )
    with pytest.raises(ValueError, match="does not match ledger run_id"):
        ledger.record(wrong_run)


def test_gateway_cancellation_interception_and_scope_phase_isolation() -> None:
    # 1. Cancellation intercepted inside gateway (DSPy wraps ModelRequestCancelled in LMUnexpectedError)
    cancel_gateway = _ScriptedGateway(
        plans=[
            [
                {
                    "attempt_no": 1,
                    "outcome": "error",
                    "usage": Usage(input_tokens=15, output_tokens=0),
                    "error": RateLimitError("busy", retry_after=0),
                },
                {
                    "attempt_no": 2,
                    "check_cancel": True,
                    "outcome": "ok",
                    "usage": Usage(input_tokens=15, output_tokens=5),
                    "text": '{"label": "A"}',
                },
            ]
        ]
    )
    ctrl = ExecutionControl("cancel-gw")
    template = dspy.LM("offline/review", engine=cancel_gateway, cache=False, num_retries=0)
    ctx = ExecutionContext(
        task_lm=template,
        task_adapter=dspy.JSONAdapter(),
        control=ctrl,
        mode="evaluate",
    )

    # Cancel right after attempt 1 is reported, before attempt 2 sends
    orig_bind = cancel_gateway.bind

    def _bind_with_cancel_on_first_attempt(**kwargs: Any) -> Any:
        orig_on_attempt = kwargs["on_attempt"]

        def _wrapped_on_attempt(rec: AttemptRecord) -> None:
            orig_on_attempt(rec)
            ctrl.request_cancel()

        kwargs["on_attempt"] = _wrapped_on_attempt
        return orig_bind(**kwargs)

    cancel_gateway.bind = _bind_with_cancel_on_first_attempt  # type: ignore[method-assign]

    with pytest.raises(ExecutionCancelled) as exc_info:
        ctx.predict(dspy.Predict("review -> label"), _row("s1", "hi"))
    assert exc_info.value.run_id == "cancel-gw"
    # Attempt 1 was actually sent and accounted; attempt 2 was intercepted and not sent
    assert len(ctx.statistics().attempts) == 1
    assert ctx.statistics().attempts[0].outcome == "error"

    # 2. Scope closure between SEARCHING and EVALUATING isolates late attempts and late errors
    gw2 = _ScriptedGateway(
        plans=[
            [
                {
                    "attempt_no": 1,
                    "outcome": "ok",
                    "usage": Usage(input_tokens=20, output_tokens=4),
                    "text": '{"label": "A"}',
                }
            ]
        ]
    )
    tpl2 = dspy.LM("offline/review", engine=gw2, cache=False, num_retries=0)
    run_ctx = ExecutionContext(
        task_lm=tpl2,
        reflection_lm=tpl2,
        task_adapter=dspy.JSONAdapter(),
        mode="run",
    )
    run_ctx.enter_phase("SEARCHING")
    search_bound = bind_lm(tpl2, run_ctx, phase="SEARCHING", role="task")
    assert search_bound.cache is False and search_bound.num_retries == 0
    search_binding = gw2.bindings[-1]
    assert search_binding["cancelled"]() is False

    # Transition SEARCHING -> EVALUATING closes SEARCHING scopes
    run_ctx.enter_phase("EVALUATING")
    assert search_binding["cancelled"]() is True

    # Late attempt & late failure from closed SEARCHING scope must NOT pollute EVALUATING stats or finish()
    late_attempt = AttemptRecord(
        run_id=run_ctx.run_id,
        phase="SEARCHING",
        role="task",
        model="offline/review",
        request_id="late-req-1",
        attempt_id="late-att-1",
        attempt_no=1,
        outcome="unknown",
        usage=Usage(),
        elapsed_seconds=1.5,
    )
    search_binding["on_attempt"](late_attempt)
    search_binding["on_failure"](RuntimeError("stale straggler timeout"))

    assert run_ctx.statistics().attempts == ()
    assert run_ctx.late_attempts == (late_attempt,)

    # Evaluation proceeds cleanly and finishes SUCCEEDED
    pred = run_ctx.predict(dspy.Predict("review -> label"), _row("e1", "eval sample"))
    assert pred.label == "A"
    run_ctx.finish()
    assert run_ctx.statistics().task_requests == 1
    assert len(run_ctx.statistics().attempts) == 1


def test_swallowed_gateway_fatal_error_raised_at_check_and_concurrent_lazy_bind_once() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    # 1. Gateway reports on_failure but swallows exception -> context.check() MUST raise ExecutionFailed
    class _SwallowingGateway:
        def __init__(self) -> None:
            self.bind_calls = 0

        def complete(self, request: Request) -> Response:
            raise AssertionError("unbound")

        def bind(self, *, on_failure: Callable[[Exception], None], **kwargs: Any) -> Any:
            self.bind_calls += 1

            class _Bound:
                def complete(self, request: Request) -> Response:
                    on_failure(RateLimitError("provider swallowed error", retry_after=0))
                    return Response(
                        id=None,
                        model=request.model,
                        message=Message.assistant('{"label": "A"}'),
                        finish_reason="stop",
                        usage=Usage(),
                    )

            return _Bound()

    swallow_gw = _SwallowingGateway()
    swallow_lm = dspy.LM("offline/swallow", engine=swallow_gw, cache=False, num_retries=0)
    swallow_ctx = ExecutionContext(
        task_lm=swallow_lm,
        task_adapter=dspy.JSONAdapter(),
        mode="evaluate",
    )
    swallow_ctx.predict(dspy.Predict("review -> label"), _row("s1", "hi"))
    with pytest.raises(ExecutionFailed) as exc_info:
        swallow_ctx.check()
    assert exc_info.value.code == "MODEL"
    assert isinstance(exc_info.value.__cause__, RateLimitError)

    # 2. Concurrent predict threads racing on first lazy task_lm access bind EXACTLY ONCE
    workers = 4
    start_gate = threading.Barrier(workers, timeout=5.0)

    class _ConcurrentGateway:
        def __init__(self) -> None:
            self.bind_count = 0
            self._lock = threading.Lock()

        def complete(self, request: Request) -> Response:
            raise AssertionError("unbound")

        def bind(
            self,
            *,
            run_id: str,
            phase: Any,
            role: Any,
            on_attempt: Callable[[AttemptRecord], None],
            **kwargs: Any,
        ) -> Any:
            with self._lock:
                self.bind_count += 1
            counter = {"n": 0}
            c_lock = threading.Lock()

            class _Bound:
                def complete(self, request: Request) -> Response:
                    with c_lock:
                        counter["n"] += 1
                        idx = counter["n"]
                    on_attempt(
                        AttemptRecord(
                            run_id=run_id,
                            phase=phase,
                            role=role,
                            model=request.model,
                            request_id=f"c-req-{idx}",
                            attempt_id=f"c-att-{idx}",
                            attempt_no=1,
                            outcome="ok",
                            usage=Usage(input_tokens=10, output_tokens=2),
                            elapsed_seconds=0.01,
                        )
                    )
                    return Response(
                        id=f"p-{idx}",
                        model=request.model,
                        message=Message.assistant('{"label": "A"}'),
                        finish_reason="stop",
                        usage=Usage(input_tokens=10, output_tokens=2),
                    )

            return _Bound()

    conc_gw = _ConcurrentGateway()
    conc_lm = dspy.LM("offline/conc", engine=conc_gw, cache=False, num_retries=0)
    conc_ctx = ExecutionContext(
        task_lm=conc_lm,
        task_adapter=dspy.JSONAdapter(),
        mode="evaluate",
    )
    prog = dspy.Predict("review -> label")

    def _worker(i: int) -> str:
        start_gate.wait()
        return str(conc_ctx.predict(prog, _row(f"s{i}", f"review-{i}")).label)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_worker, range(workers)))

    assert results == ["A"] * workers
    assert conc_gw.bind_count == 1
    assert len(conc_ctx._scopes) == 1
    assert conc_ctx.statistics().task_requests == workers
    assert len(conc_ctx.statistics().attempts) == workers
