"""End-to-end GEPA budget accounting at interruption and stop boundaries."""

from threading import Event, Lock

import pytest
from test_baseline_reuse import _build_task, _make_gateway

from sprint.engine import (
    ExecutionCancelled,
    ExecutionControl,
    ExecutionFailed,
    ModelBudgetExhaustedError,
    ModelGatewayError,
    ObserverConfig,
    RuntimeConfig,
    SprintEngine,
    TokenUsage,
)
from sprint.engine._integrations.gepa import GEPAMetricAdapter
from sprint.engine.storage import MemoryTaskStorage


def _case(reuse, budget, events, *, threads=1, on_update=None):
    gateway, transport = _make_gateway(["A", "B", "A", "C", "A", "B"], ["New instruction."])
    control = ExecutionControl("search")

    def observe(event):
        if event.run_id == control.run_id:
            events.append(event)
            if event.kind == "BUDGET_UPDATED" and on_update is not None:
                on_update(control, event.payload.details["metric_calls"])

    engine = SprintEngine(
        storage=MemoryTaskStorage(),
        gateway=gateway,
        observer=ObserverConfig(event_handler=observe),
        runtime=RuntimeConfig(num_threads=threads, capture_search_predictions=True),
    )
    task = engine.tasks.create(_build_task(max_metric_calls=budget))
    seed_program = task.programs.create(task.definition.seed_spec_id, "task-model")
    task = task.refresh()
    if reuse:
        task.evaluate(seed_program.program_id, split="validation").execute()
        transport.task_requests.clear()
        task = task.refresh()
    return task, seed_program.program_id, control, transport


def _budget_updates(events):
    return [event.payload.details["metric_calls"] for event in events if event.kind == "BUDGET_UPDATED"]


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("during_validation", [False, True])
def test_cancelled_batch_only_reports_completed_scores(monkeypatch, reuse, during_validation):
    seed = 0 if reuse else 2
    events = []
    accepted = []
    scored = []
    first_validation = Event()

    def on_update(control, count):
        if not during_validation and count == seed + 2:
            accepted.append(control.request_cancel())

    task, program_id, control, transport = _case(
        reuse, seed + 4, events, threads=2 if during_validation else 1, on_update=on_update
    )
    original = GEPAMetricAdapter.__call__

    def score(self, gold, pred, trace, pred_name, pred_trace):
        result = original(self, gold, pred, trace, pred_name, pred_trace)
        if pred_name is None:
            scored.append(gold.sample_id)
            if len(scored) == seed + 3:
                first_validation.set()
        return result

    monkeypatch.setattr(GEPAMetricAdapter, "__call__", score)
    if during_validation:
        orig_complete = transport.complete
        lock = Lock()

        def cancel_in_gateway(request):
            with lock:
                response = orig_complete(request)
                last = len(transport.task_requests) == seed + 4
            if last:
                assert first_validation.wait(5)
                accepted.append(control.request_cancel())
            return response

        monkeypatch.setattr(transport, "complete", cancel_in_gateway)

    plan = task.optimize(program_id, mode="search", reflection_model_id="reflection-model")
    assert plan.ok and plan.baseline_reuse.reused is reuse
    with pytest.raises(ExecutionCancelled):
        plan.execute(control=control)
    assert accepted == [True]
    assert len(transport.task_requests) == seed + (4 if during_validation else 2)
    assert len(scored) == seed + (3 if during_validation else 2)
    assert _budget_updates(events) == (
        ([] if reuse else [2]) + [seed + 1, seed + 2] + ([seed + 3] if during_validation else [])
    )
    progress = [event.payload.search for event in events if event.kind == "PROGRESS"][-1]
    assert progress.metric_calls == len(scored)
    assert progress.candidate_count == 1
    (iteration,) = [e.payload for e in events if e.kind == "ITERATION_FINISHED"]
    assert (iteration.outcome, iteration.metric_calls) == ("INTERRUPTED", len(scored))
    assert task.refresh().runs.get(control.run_id).status == "CANCELLED"


@pytest.mark.parametrize("during_seed", [True, False])
def test_scoring_failure_keeps_partial_progress_and_cause(monkeypatch, during_seed):
    events = []
    task, program_id, control, _ = _case(not during_seed, 4, events)
    original = GEPAMetricAdapter.__call__
    failure = RuntimeError("host scoring failure")

    def score(self, gold, *args, **kwargs):
        if gold.sample_id == "val-2":
            raise failure
        return original(self, gold, *args, **kwargs)

    monkeypatch.setattr(GEPAMetricAdapter, "__call__", score)
    with pytest.raises(ExecutionFailed) as error:
        task.optimize(program_id, mode="search", reflection_model_id="reflection-model").execute(control=control)
    assert error.value.__cause__ is failure
    assert _budget_updates(events) == ([1] if during_seed else [1, 2, 3])
    progress = [e.payload.search for e in events if e.kind == "PROGRESS"][-1]
    assert progress.metric_calls == (1 if during_seed else 3)
    assert progress.candidate_count == (0 if during_seed else 1)
    assert [e.payload.outcome for e in events if e.kind == "ITERATION_FINISHED"] == (
        [] if during_seed else ["FAILED"]
    )
    assert task.refresh().runs.get(control.run_id).status == "FAILED"


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("request_stop", [False, True])
def test_denied_validation_wins_over_same_iteration_stop(reuse, request_stop):
    seed = 0 if reuse else 2
    events, snapshots, requests = [], [], []

    def on_update(control, count):
        if request_stop and count == seed + 2:
            requests.append(control.request_stop_search())

    def stop(snapshot):
        snapshots.append(snapshot.metric_calls)
        return snapshot.iteration >= 1

    task, program_id, control, transport = _case(reuse, seed + 3, events, on_update=on_update)
    plan = task.optimize(program_id, mode="search", reflection_model_id="reflection-model", stop_condition=stop)
    result = plan.execute(control=control)
    assert len(transport.task_requests) == seed + 2
    assert requests == ([True] if request_stop else [])
    assert result.statistics.stop_reason == "BUDGET"
    assert snapshots == [seed, seed + 2]
    assert [e.payload.reason for e in events if e.kind == "SEARCH_STOPPED"] == ["BUDGET"]
    assert task.refresh().runs.get(control.run_id).stop_reason == "BUDGET"


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("funded", [True, False])
def test_whole_validation_ids_match_attempts(reuse, funded):
    seed = 0 if reuse else 2
    task, program_id, control, transport = _case(
        reuse, seed + (4 if funded else 3), [], threads=2
    )
    result = task.optimize(
        program_id, mode="search", reflection_model_id="reflection-model"
    ).execute(control=control)
    assert set(result.validation_records) == ({"0", "1"} if funded else {"0"})
    expected = {("0", "tr-1"), (None, "tr-1")}
    if not reuse:
        expected.update({("0", "val-1"), ("0", "val-2")})
    if funded:
        expected.update({("1", "val-1"), ("1", "val-2")})
    assert len(transport.task_requests) == len(expected)
    calls = [
        (row.candidate_id, row.sample_id)
        for row in result.runtime_statistics.attempts
        if row.run_id == control.run_id and row.role == "task"
    ]
    assert len(calls) == len(expected)
    assert set(calls) == expected


@pytest.mark.parametrize("stage", ["minibatch", "reflection", "validation"])
def test_gateway_budget_mid_iteration_graceful_stop(monkeypatch, stage):
    events = []
    # Seed (2) + iter1: parent(1)+child(1)+val(2) = 6; iter2 needs extra headroom.
    task, program_id, control, transport = _case(False, 12, events, threads=1)
    orig_complete = transport.complete
    quota_err = ModelBudgetExhaustedError(
        "quota reached",
        error_code="QUOTA_EXCEEDED",
        http_status=429,
        usage=TokenUsage(input_tokens=10, output_tokens=0),
    )

    def complete(request):
        if stage == "reflection" and request.role == "reflection":
            raise quota_err
        if stage == "minibatch" and request.role == "task" and len(transport.task_requests) == 2:
            raise quota_err
        if stage == "validation" and request.role == "task" and len(transport.task_requests) == 4:
            raise quota_err
        return orig_complete(request)

    monkeypatch.setattr(transport, "complete", complete)
    result = task.optimize(
        program_id, mode="search", reflection_model_id="reflection-model"
    ).execute(control=control)

    expected_calls = {"minibatch": 2, "reflection": 3, "validation": 4}[stage]
    assert result.statistics.stop_reason == "GATEWAY_BUDGET"
    assert result.statistics.metric_calls == expected_calls
    assert result.statistics.budget_exhausted_iterations == 1
    assert result.statistics.skipped_iterations == 0
    assert result.statistics.failed_iterations == 0
    assert [c.candidate_id for c in result.candidates] == ["0"]
    assert set(result.validation_records) == {"0"}
    assert result.iterations[-1].outcome == "BUDGET_EXHAUSTED"
    assert [e.payload.reason for e in events if e.kind == "SEARCH_STOPPED"] == ["GATEWAY_BUDGET"]
    run_record = task.refresh().runs.get(control.run_id)
    assert run_record.status == "SUCCEEDED"
    assert run_record.stop_reason == "GATEWAY_BUDGET"
    err_attempts = [
        a for a in result.runtime_statistics.attempts
        if a.outcome == "error" and a.error_code == "QUOTA_EXCEEDED"
    ]
    assert len(err_attempts) == 1
    assert err_attempts[0].http_status == 429
    assert err_attempts[0].usage.input_tokens == 10


def test_gateway_budget_parallel_validation_preserves_prior_candidates_and_aborts_queued(monkeypatch):
    events = []
    scored = []
    first_val_done = Event()
    task, program_id, control, transport = _case(False, 10, events, threads=2)
    orig_score = GEPAMetricAdapter.__call__

    def score(self, gold, pred, trace, pred_name, pred_trace):
        out = orig_score(self, gold, pred, trace, pred_name, pred_trace)
        if pred_name is None:
            scored.append((gold.sample_id, len(scored) + 1))
            if len(scored) == 5:
                first_val_done.set()
        return out

    monkeypatch.setattr(GEPAMetricAdapter, "__call__", score)
    orig_complete = transport.complete
    lock = Lock()
    task_calls = 0

    def complete(request):
        nonlocal task_calls
        if request.role == "task":
            with lock:
                task_calls += 1
                num = task_calls
            if num == 6:
                assert first_val_done.wait(5)
                raise ModelBudgetExhaustedError(
                    "val quota", error_code="QUOTA_EXCEEDED", http_status=429
                )
        return orig_complete(request)

    monkeypatch.setattr(transport, "complete", complete)
    result = task.optimize(
        program_id, mode="search", reflection_model_id="reflection-model"
    ).execute(control=control)

    assert result.statistics.stop_reason == "GATEWAY_BUDGET"
    assert [c.candidate_id for c in result.candidates] == ["0"]
    assert set(result.validation_records) == {"0"}
    assert result.statistics.metric_calls == 5
    assert result.statistics.budget_exhausted_iterations == 1
    assert result.iterations[-1].outcome == "BUDGET_EXHAUSTED"
    assert task.refresh().runs.get(control.run_id).status == "SUCCEEDED"


def test_gateway_budget_during_seed_fails_closed(monkeypatch):
    events = []
    task, program_id, control, transport = _case(False, 6, events)
    quota_err = ModelBudgetExhaustedError(
        "seed quota", error_code="QUOTA_EXCEEDED", http_status=429
    )
    orig_complete = transport.complete

    def complete(request):
        if len(transport.task_requests) == 1:
            raise quota_err
        return orig_complete(request)

    monkeypatch.setattr(transport, "complete", complete)
    with pytest.raises(ExecutionFailed) as exc_info:
        task.optimize(
            program_id, mode="search", reflection_model_id="reflection-model"
        ).execute(control=control)
    assert exc_info.value.code == "MODEL"
    assert exc_info.value.__cause__ is quota_err
    assert exc_info.value.partial.search is None
    assert task.refresh().runs.get(control.run_id).status == "FAILED"


def test_non_budget_http_429_still_fails_closed(monkeypatch):
    events = []
    task, program_id, control, transport = _case(False, 6, events)
    rate_err = ModelGatewayError("rate limit", error_code="RATE_LIMIT", http_status=429)
    orig_complete = transport.complete

    def complete(request):
        if request.role == "task" and len(transport.task_requests) == 2:
            raise rate_err
        return orig_complete(request)

    monkeypatch.setattr(transport, "complete", complete)
    with pytest.raises(ExecutionFailed) as exc_info:
        task.optimize(
            program_id, mode="search", reflection_model_id="reflection-model"
        ).execute(control=control)
    assert exc_info.value.code == "MODEL"
    cause = exc_info.value.__cause__
    assert cause is rate_err or getattr(cause, "__cause__", None) is rate_err
    assert task.refresh().runs.get(control.run_id).status == "FAILED"


@pytest.mark.parametrize("winner", ["fatal", "cancel"])
def test_fatal_error_and_cancel_win_over_concurrent_gateway_budget(monkeypatch, winner):
    from threading import Barrier

    events = []
    both_entered = Barrier(2, timeout=5)
    budget_fired = Event()
    task, program_id, control, transport = _case(False, 10, events, threads=2)
    orig_complete = transport.complete
    lock = Lock()
    val_calls = 0

    def complete(request):
        nonlocal val_calls
        if request.role == "task":
            with lock:
                if len(transport.task_requests) >= 4:
                    val_calls += 1
                    idx = val_calls
                else:
                    idx = 0
            if idx in (1, 2):
                both_entered.wait()
            if idx == 1:
                budget_fired.set()
                raise ModelBudgetExhaustedError(
                    "quota hit", error_code="QUOTA_EXCEEDED", http_status=429
                )
            if idx == 2:
                assert budget_fired.wait(5)
                if winner == "fatal":
                    raise ModelGatewayError("upstream 500", error_code="HTTP_500", http_status=500)
                assert control.request_cancel() is True
                return orig_complete(request)
        return orig_complete(request)

    monkeypatch.setattr(transport, "complete", complete)
    expected_exc = ExecutionFailed if winner == "fatal" else ExecutionCancelled
    with pytest.raises(expected_exc):
        task.optimize(
            program_id, mode="search", reflection_model_id="reflection-model"
        ).execute(control=control)
    expected_status = "FAILED" if winner == "fatal" else "CANCELLED"
    assert task.refresh().runs.get(control.run_id).status == expected_status


@pytest.mark.parametrize("allow_eval", [True, False])
def test_mode_run_seals_search_before_evaluating_fresh_scope(monkeypatch, allow_eval):
    events = []
    task, program_id, control, transport = _case(False, 8, events, threads=1)
    orig_complete = transport.complete

    def complete(request):
        if request.phase == "SEARCHING" and request.role == "reflection":
            raise ModelBudgetExhaustedError(
                "search quota", error_code="QUOTA_EXCEEDED", http_status=429
            )
        if not allow_eval and request.phase == "EVALUATING":
            raise ModelBudgetExhaustedError(
                "eval quota", error_code="QUOTA_EXCEEDED", http_status=429
            )
        return orig_complete(request)

    monkeypatch.setattr(transport, "complete", complete)
    plan = task.optimize(program_id, mode="run", reflection_model_id="reflection-model")
    if allow_eval:
        result = plan.execute(control=control)
        assert result.search.statistics.stop_reason == "GATEWAY_BUDGET"
        assert [c.candidate_id for c in result.search.candidates] == ["0"]
        assert "0" in result.evaluation.reports
        assert task.refresh().runs.get(control.run_id).status == "SUCCEEDED"
    else:
        with pytest.raises(ExecutionFailed) as exc_info:
            plan.execute(control=control)
        assert exc_info.value.code == "MODEL"
        assert exc_info.value.partial.search is not None
        assert exc_info.value.partial.search.statistics.stop_reason == "GATEWAY_BUDGET"
        assert [c.candidate_id for c in exc_info.value.partial.search.candidates] == ["0"]
        assert task.refresh().runs.get(control.run_id).status == "FAILED"


def test_standalone_evaluate_fails_closed_on_gateway_budget(monkeypatch):
    events = []
    task, program_id, control, transport = _case(False, 6, events, threads=1)
    quota_err = ModelBudgetExhaustedError(
        "eval quota", error_code="QUOTA_EXCEEDED", http_status=429
    )

    def complete(request):
        raise quota_err

    monkeypatch.setattr(transport, "complete", complete)
    with pytest.raises(ExecutionFailed) as exc_info:
        task.evaluate(program_id, split="validation").execute(control=control)
    assert exc_info.value.code == "MODEL"
    cause = exc_info.value.__cause__
    assert cause is quota_err or getattr(cause, "__cause__", None) is quota_err
    assert task.refresh().runs.get(control.run_id).status == "FAILED"
