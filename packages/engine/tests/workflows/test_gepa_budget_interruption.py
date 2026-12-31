"""End-to-end GEPA budget accounting at interruption and stop boundaries."""

from threading import Event, Lock

import pytest
from test_baseline_reuse import _build_task, _make_gateway

from sprint.engine import (
    ExecutionCancelled,
    ExecutionControl,
    ExecutionFailed,
    ModelProfile,
    ObserverConfig,
    RuntimeConfig,
    SprintEngine,
)
from sprint.engine._integrations.gepa import GEPAMetricAdapter
from sprint.engine.storage import MemoryTaskStorage

_TASK = ModelProfile(profile_id="task", endpoint_id="task-ep", model="task-model")
_REFLECTION = ModelProfile(profile_id="refl", endpoint_id="refl-ep", model="reflection-model")


def _case(reuse, budget, events, *, threads=1, on_update=None, trace_sink=None):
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
        observer=ObserverConfig(event_handler=observe, trace_sink=trace_sink),
        runtime=RuntimeConfig(num_threads=threads, capture_search_predictions=True),
    )
    task = engine.tasks.create(_build_task(max_metric_calls=budget))
    seed_program = task.programs.create(task.definition.seed_spec_id, _TASK)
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
        stream = transport.stream
        lock = Lock()

        def cancel_in_transport(request):
            with lock:
                response = stream(request)
                last = len(transport.task_requests) == seed + 4
            if last:
                assert first_validation.wait(5)
                accepted.append(control.request_cancel())
            return response

        monkeypatch.setattr(transport, "stream", cancel_in_transport)

    plan = task.optimize(program_id, mode="search", reflection_profile=_REFLECTION)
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
        task.optimize(program_id, mode="search", reflection_profile=_REFLECTION).execute(control=control)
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
    plan = task.optimize(program_id, mode="search", reflection_profile=_REFLECTION, stop_condition=stop)
    result = plan.execute(control=control)
    assert len(transport.task_requests) == seed + 2
    assert requests == ([True] if request_stop else [])
    assert result.statistics.stop_reason == "BUDGET"
    assert snapshots == [seed, seed + 2]
    assert [e.payload.reason for e in events if e.kind == "SEARCH_STOPPED"] == ["BUDGET"]
    assert task.refresh().runs.get(control.run_id).stop_reason == "BUDGET"


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("funded", [True, False])
def test_whole_validation_ids_match_traces_and_attempts(reuse, funded):
    seed = 0 if reuse else 2
    traces = []
    task, program_id, control, transport = _case(
        reuse, seed + (4 if funded else 3), [], threads=2, trace_sink=traces.append
    )
    result = task.optimize(program_id, mode="search", reflection_profile=_REFLECTION).execute(control=control)
    assert set(result.validation_records) == ({"0", "1"} if funded else {"0"})
    expected = {("0", "tr-1"), (None, "tr-1")}
    if not reuse:
        expected.update({("0", "val-1"), ("0", "val-2")})
    if funded:
        expected.update({("1", "val-1"), ("1", "val-2")})
    assert len(transport.task_requests) == len(expected)
    for ledger in (traces, result.runtime_statistics.attempts):
        calls = [
            (row.candidate_id, row.sample_id)
            for row in ledger if row.run_id == control.run_id and row.role == "task"
        ]
        assert len(calls) == len(expected)
        assert set(calls) == expected
