"""Live prediction capture contracts against the pinned DSPy and GEPA."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Barrier, Event, Lock, current_thread, local
from types import SimpleNamespace

import dspy
import pytest
from dspy.utils.callback import BaseCallback
from test_gepa_search import (
    CancelledError,
    FakeContext,
    RecordingDummyLM,
    _make_example,
    _make_seed_records,
    _single_target,
    _SinglePredictModule,
    _TwoStepModule,
)

from sprint.engine import ExecutionCancelled, ExecutionControl, ExecutionFailed
from sprint.engine._contracts import (
    ClassificationTask,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
    RuntimeConfig,
)
from sprint.engine._evaluation import SampleEvaluator
from sprint.engine._integrations.budget import SearchBudget
from sprint.engine._integrations.callbacks import ExecutionErrorTracker
from sprint.engine._integrations.capture import ValidationCapture
from sprint.engine._integrations.gepa import search
from sprint.engine._runtime import ExecutionContext
from sprint.engine.results import PredictionStatus


def _task():
    return ClassificationTask(
        program=_SinglePredictModule(),
        targets=_single_target(),
        dataset=Dataset(
            train=[_make_example("train", "train review", "C")],
            validation=[_make_example("v2", "first", "A"), _make_example("v1", "second", "B")],
            version="snapshot",
        ),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=6, reflection_minibatch_size=1),
    )


def _run(enabled: bool, callbacks=(), threads=1):
    ctx = FakeContext(
        run_id="capture",
        task_lm=RecordingDummyLM([{"label": p} for p in ("A", "illegal", "A", "C", "B", "B")]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Check the review first."}]),
        runtime=RuntimeConfig(num_threads=threads, capture_search_predictions=enabled),
    )
    ctx.dspy_callbacks = callbacks
    return search(_task(), ctx)


def test_gepa_internal_evaluators_keep_the_straggler_defaults():
    observed = []

    class Probe(BaseCallback):
        def on_evaluate_start(self, call_id, instance, inputs):
            observed.append((
                tuple(ex.sample_id for ex in instance.devset),
                instance.timeout, instance.straggler_limit,
            ))

    _run(True, [Probe()])
    assert observed == [
        (("v2", "v1"), 120, 3),  # seed
        (("train",), 120, 3),  # reflection
        (("train",), 120, 3),  # proposal
        (("v2", "v1"), 120, 3),  # child
    ]
    for invalid in (0, -1, None, True, 1.5):
        with pytest.raises(ValueError, match="positive integers"):
            RuntimeConfig(num_threads=invalid)
    assert RuntimeConfig(evaluation_num_threads=2).num_threads == 1


def test_parallel_validation_overlaps_and_captures_seed_and_child(monkeypatch):
    barrier = Barrier(2, timeout=5)
    evaluate = SampleEvaluator.evaluate
    batches = []

    class Probe(BaseCallback):
        def on_evaluate_start(self, call_id, instance, inputs):
            batches.append(instance)

    def concurrent(self, gold, pred, **kwargs):
        if gold.sample_id.startswith("v"):
            barrier.wait()
        return evaluate(self, gold, pred, **kwargs)

    monkeypatch.setattr(SampleEvaluator, "evaluate", concurrent)
    result = _run(True, [Probe()], threads=2)
    assert len(batches) == 4
    assert all(batch.timeout == 0 and batch.max_errors == 1 for batch in batches)
    assert result.statistics.metric_calls == 6
    assert set(result.validation_records) == {"0", "1"}
    for candidate in result.candidates:
        rows = result.validation_records[candidate.candidate_id]
        assert [r.sample_id for r in rows] == ["v2", "v1"]
        assert {r.sample_id: r.score for r in rows} == candidate.validation_sample_scores


def test_competing_batches_cannot_share_the_same_budget_remainder():
    budget = SearchBudget(3, 2, reuse_seed=True)
    barrier = Barrier(2, timeout=5)

    def attempt(branch):
        barrier.wait()
        return budget.admit(2, branch)

    with ThreadPoolExecutor(max_workers=2) as workers:
        admitted = list(workers.map(attempt, ["MERGE", "REFLECTION"]))
    assert sum(admitted) == 1
    assert budget.admitted == 2
    assert not budget.admit(1, "REFLECTION")  # denial is latched, no smaller fallback
    assert budget.interrupt() == 0


class BudgetExceededError(RuntimeError):
    """Caller-owned gateway budget exception."""


@pytest.mark.parametrize("failure", [None, BudgetExceededError, RuntimeError])
def test_parallel_abort_isolates_inflight_request(monkeypatch, failure):
    control = ExecutionControl()
    release = Event()
    workers = []
    lock = Lock()
    lm = RecordingDummyLM([{"label": "A"}, {"label": "B"}])
    complete = lm._engine_spec.complete
    remembered = []
    remember = ValidationCapture.remember

    def observe(self, *args):
        remembered.append(args)
        remember(self, *args)

    def respond(request):
        with lock:
            workers.append(current_thread())
            first = len(workers) == 1
        if first:
            assert release.wait(timeout=10)
            return complete(request)
        if failure:
            raise failure("gateway stopped")
        control.request_cancel()
        return complete(request)

    monkeypatch.setattr(ValidationCapture, "remember", observe)
    monkeypatch.setattr(lm._engine_spec, "complete", respond)
    events = []
    context = ExecutionContext(
        control=control,
        mode="search",
        runtime=RuntimeConfig(num_threads=2, capture_search_predictions=True),
        event_handler=events.append,
        task_lm=lm,
        reflection_lm=RecordingDummyLM([]),
    )
    try:
        with pytest.raises(ExecutionFailed if failure else ExecutionCancelled) as caught:
            try:
                search(_task(), context)
            except Exception as exc:
                wrapped = context.fail(exc)
                if wrapped is exc:
                    raise
                raise wrapped from exc
        assert len(workers) == 2 and workers[0].is_alive()
        if failure:
            assert caught.value.code == "MODEL"
            assert isinstance(caught.value.__cause__.__cause__, failure)
        before = list(events)
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=5)
    assert not any(worker.is_alive() for worker in workers)
    assert events == before
    assert not remembered


def test_dspy_can_return_while_original_gateway_call_is_still_running():
    release, finished = Event(), Event()
    lock = Lock()
    sent = []

    def gateway(text):
        with lock:
            sent.append(text)
            original = len(sent) == 1
        if original:
            release.wait(timeout=10)
            finished.set()
        return dspy.Prediction(label="B" if original else "A")

    row = dspy.Example(text="slow", label="A").with_inputs("text")
    evaluate = dspy.Evaluate(
        devset=[row], metric=lambda g, p: float(g.label == p.label),
        num_threads=2, timeout=0.01, straggler_limit=1,
    )
    try:
        result = evaluate(gateway)
        assert sent == ["slow", "slow"]
        assert not finished.is_set()
        assert len(result.results) == 1 and result.results[0][1].label == "A"
    finally:
        release.set()
    assert finished.wait(timeout=5)


def test_real_gepa_capture_preserves_calls_and_adopted_records(monkeypatch):
    calls = []
    evaluate = SampleEvaluator.evaluate

    def counted(self, gold, pred, **kwargs):
        calls.append(gold.sample_id)
        return evaluate(self, gold, pred, **kwargs)

    monkeypatch.setattr(SampleEvaluator, "evaluate", counted)
    off = _run(False)
    before = calls.copy()
    calls.clear()
    on = _run(True)
    assert calls == before
    assert len(calls) == 6  # Reflective feedback must reuse the original scored row.
    assert calls.count("v1") == calls.count("v2") == 2
    assert off.validation_records is off.validation_dataset_version is None
    assert on.validation_dataset_version == "snapshot"
    assert off.runtime_statistics == on.runtime_statistics
    assert on.runtime_statistics.task_requests == 6
    assert on.runtime_statistics.reflection_requests == 1
    assert off.statistics == on.statistics
    assert on.statistics.metric_calls == 6
    assert off.iterations == on.iterations
    assert on.validation_records is not None
    assert set(on.validation_records) == {"0", "1"}
    for candidate in on.candidates:
        rows = on.validation_records[candidate.candidate_id]
        assert [r.sample_id for r in rows] == ["v2", "v1"]
        assert all(r.candidate_id == candidate.candidate_id and r.rationale is None for r in rows)
        assert {r.sample_id: r.score for r in rows} == candidate.validation_sample_scores
    seed, child = on.validation_records["0"], on.validation_records["1"]
    assert seed[1].status == PredictionStatus.INVALID_LABEL
    assert child[0].status == PredictionStatus.VALID
    assert seed[1].score == child[0].score == 0
    assert child[0].predicted["completeness"] == "B"


def test_merge_probe_is_not_the_official_validation(monkeypatch):
    from gepa.proposer import merge

    # Force the parent choice and a full-size probe. GEPA still performs
    # both evaluations, acceptance, registration and result extraction.
    def choose(**kwargs):
        program = dict(kwargs["program_candidates"][1])
        program["step2"] = "Merged: choose label."
        return program, 0, 1, 0

    monkeypatch.setattr(merge, "sample_and_attempt_merge_programs_by_common_predictors", choose)
    monkeypatch.setattr(
        merge.MergeProposer, "select_eval_subsample_for_merged_program", lambda *_: [0]
    )
    task = ClassificationTask(
        program=_TwoStepModule(),
        targets=_single_target(),
        dataset=Dataset(
            train=[_make_example("train", "train review", "C")],
            validation=[_make_example("val", "validation review", "B")],
        ),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=6, reflection_minibatch_size=1, use_merge=True),
    )
    ctx = FakeContext(
        run_id="merge",
        task_lm=RecordingDummyLM(
            [
                response
                for p in ("A", "A", "C", "A", "B", "C")
                for response in ({"cue": "cue"}, {"label": p})
            ]
        ),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Check the review first."}]),
        runtime=RuntimeConfig(capture_search_predictions=True),
    )
    result = search(task, ctx)
    assert result.statistics.merge_accepted == 1
    assert result.validation_records is not None
    assert set(result.validation_records) == {"0", "1", "2"}
    assert result.validation_records["2"][0].predicted["completeness"] == "C"


@pytest.mark.parametrize("budget, used, candidates", [(7, 6, 2), (9, 8, 2), (10, 10, 3)])
def test_merge_budget_stops_before_probe_or_full_validation(monkeypatch, budget, used, candidates):
    from gepa.proposer import merge

    def choose(**kwargs):
        program = dict(kwargs["program_candidates"][1])
        program["step2"] = "Merged: choose label."
        return program, 0, 1, 0

    monkeypatch.setattr(merge, "sample_and_attempt_merge_programs_by_common_predictors", choose)
    monkeypatch.setattr(
        merge.MergeProposer, "select_eval_subsample_for_merged_program", lambda *_: [0, 1]
    )
    task = replace(
        _task(), program=_TwoStepModule(),
        optimizer=GEPAConfig(max_metric_calls=budget, reflection_minibatch_size=1, use_merge=True),
    )
    batches = []

    class Dispatch(BaseCallback):
        def on_evaluate_start(self, call_id, instance, inputs):
            batches.append([row.sample_id for row in instance.devset])

    scopes = []

    @contextmanager
    def scope(candidate_id, sample_id):
        scopes.append((candidate_id, sample_id))
        yield

    ctx = FakeContext(
        run_id="blocked-merge",
        task_lm=RecordingDummyLM([
            response for label in "AAACAAABCC" for response in ({"cue": "cue"}, {"label": label})
        ]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Check the review first."}]),
        runtime=RuntimeConfig(capture_search_predictions=True),
    )
    ctx.prediction_scope = scope
    ctx.dspy_callbacks = [Dispatch()]
    result = search(task, ctx)
    val = ["v2", "v1"]
    assert batches == [val, ["train"], ["train"], val] + [val] * ((used - 6) // 2)
    assert scopes == [
        ("0", "v2"), ("0", "v1"), ("0", "train"), (None, "train"),
        ("1", "v2"), ("1", "v1"), (None, "v2"), (None, "v1"), ("2", "v2"), ("2", "v1"),
    ][:used]
    assert len(ctx.task_lm.recorded_messages) == 2 * used
    assert len(ctx.reflection_lm.recorded_messages) == 1
    assert result.statistics.metric_calls == used
    assert result.statistics.stop_reason == "BUDGET"
    assert result.statistics.num_full_val_evals == len(result.candidates) == candidates
    assert result.statistics.merge_accepted == candidates - 2
    assert result.statistics.merge_attempts == int(used >= 8)
    assert result.statistics.failed_iterations == result.statistics.unknown_iterations == 0
    assert result.iterations[-1].branch == "MERGE"
    assert result.iterations[-1].outcome == ("ACCEPTED" if candidates == 3 else "BUDGET_EXHAUSTED")
    assert result.statistics.budget_exhausted_iterations == int(candidates != 3)
    assert result.statistics.skipped_iterations == 0
    assert set(result.validation_records) == {str(i) for i in range(candidates)}
    if candidates == 3:
        assert result.candidates[2].discovery_metric_calls == 8
        assert all(r.predicted["completeness"] == "C" for r in result.validation_records["2"])


@pytest.mark.parametrize("failure", [None, BudgetExceededError])
def test_cancel_or_host_error_wins_over_insufficient_validation_budget(failure):
    ctx = FakeContext(
        run_id="budget-precedence",
        task_lm=RecordingDummyLM([{"label": p} for p in "ABACAB"]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Improve."}]),
        runtime=RuntimeConfig(capture_search_predictions=True),
    )
    task = replace(_task(), optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1))

    def interrupt(stage, details):
        if stage == "budget_updated" and details["metric_calls"] == 4:
            ctx.control.cancelled = True

    def check():
        if ctx.control.cancelled:
            raise (failure or CancelledError)("interrupted")

    ctx.check = check
    ctx.on_emit_hook = interrupt
    with pytest.raises(failure or CancelledError, match="interrupted"):
        search(task, ctx)
    assert len(ctx.task_lm.recorded_messages) == 4
    assert not any(s == "search_stopped" for s, _ in ctx.events)


@pytest.mark.parametrize("reuse", [False, True])
def test_search_scopes_real_workers_and_uses_bound_profile(reuse):
    active = local()
    observed = []
    barrier = Barrier(2, timeout=5)

    @contextmanager
    def scope(candidate_id, sample_id):
        assert not hasattr(active, "row")
        active.row = (candidate_id, sample_id)
        try:
            yield
        finally:
            del active.row

    class Scoped(_SinglePredictModule):
        def forward(self, review, synopsis=""):
            if review != "train review":
                barrier.wait()
            observed.append((review, getattr(active, "row", None)))
            pred = super().forward(review, synopsis)
            pred.confidence = 0.8
            return pred

    task = replace(
        _task(), program=Scoped(),
        optimizer=GEPAConfig(max_metric_calls=4 if reuse else 6, reflection_minibatch_size=1),
    )
    seed = _make_seed_records(task.targets, task.dataset.validation, ["A", "A"]) if reuse else None
    ctx = FakeContext(
        run_id="worker-scope",
        task_lm=RecordingDummyLM([{"label": p} for p in ("ACBB" if reuse else "AAACBB")]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Check."}]),
        runtime=RuntimeConfig(num_threads=2, capture_search_predictions=True),
    )
    ctx.task_model_id = "bound-model"
    ctx.prediction_scope = scope
    result = search(task, ctx, precomputed_seed_validation=seed)
    if not reuse:
        assert sorted(observed[:2]) == [("first", ("0", "v2")), ("second", ("0", "v1"))]
    assert observed[-4:-2] == [("train review", ("0", "train")), ("train review", (None, "train"))]
    assert sorted(observed[-2:]) == [("first", ("1", "v2")), ("second", ("1", "v1"))]
    assert len(observed) == (4 if reuse else 6)
    assert not hasattr(active, "row")
    for cid in (["1"] if reuse else ["0", "1"]):
        records = result.validation_records[cid]
        assert all(r.signals["completeness"].profile_id == "bound-model" for r in records)


@pytest.mark.parametrize("missing", [False, True])
def test_reject_unconfirmed_official_validation_id_without_capture(monkeypatch, missing):
    from gepa.core import engine

    notify = engine.notify_callbacks

    def mismatch(callbacks, name, event):
        if name == "on_valset_evaluated" and event["candidate_idx"] == 1:
            if missing:
                return
            event = {**event, "candidate_idx": 2}
        return notify(callbacks, name, event)

    monkeypatch.setattr(engine, "notify_callbacks", mismatch)
    with pytest.raises(RuntimeError, match="validation candidate"):
        _run(False)


@pytest.mark.parametrize("reuse", [False, True])
def test_real_progress_events_reconcile_when_validation_is_denied(reuse):
    task = _task()
    seed = _make_seed_records(task.targets, task.dataset.validation, ["A", "B"]) if reuse else None
    cost = 0 if reuse else 2
    task = replace(
        task, optimizer=GEPAConfig(max_metric_calls=cost + 3, reflection_minibatch_size=1)
    )
    events = []
    ctx = ExecutionContext(
        mode="search",
        event_handler=events.append,
        task_lm=RecordingDummyLM([{"label": p} for p in ("AB" if not reuse else "") + "AC"]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Improve."}]),
        runtime=RuntimeConfig(capture_search_predictions=True),
    )
    ctx.enter_phase("SEARCHING")
    events.clear()
    result = search(task, ctx, precomputed_seed_validation=seed)
    ctx.seal_search(result)
    ctx.finish()
    snapshots = [e.payload.search for e in events if e.kind == "PROGRESS"]
    assert snapshots[0].metric_calls == 0
    assert all(s.max_metric_calls == cost + 3 for s in snapshots)
    assert snapshots[-1].metric_calls == result.statistics.metric_calls == cost + 2
    assert snapshots[-1].stop_reason == "BUDGET"
    assert snapshots[-1].candidate_count == 1
    budget = [e.payload.details for e in events if e.kind == "BUDGET_UPDATED"]
    assert [d["metric_calls"] for d in budget] == ([1, 2] if reuse else [2, 3, 4])
    assert sum(d["delta"] for d in budget) == cost + 2
    assert [e.payload.metric_calls for e in events if e.kind == "ITERATION_FINISHED"] == [cost + 2]
    assert [e.payload.metric_calls for e in events if e.kind == "SEARCH_STOPPED"] == [cost + 2]


@pytest.mark.parametrize(
    "fault", ["metric", "prediction", "sample", "coverage", "score", "duplicate", "details", None]
)
def test_only_adopted_evidence_binds_and_inconsistencies_fail_closed(fault):
    errors = ExecutionErrorTracker()
    gold = _make_example("val", "validation", "A")
    capture = ValidationCapture([gold], ("val",), errors)
    capture.on_evaluate_start("eval", SimpleNamespace(devset=[gold]), {})
    evaluator = SampleEvaluator(_single_target(), EvaluationPolicy())
    pred = dspy.Prediction(label="B", rationale="private")
    record = evaluator.evaluate(gold, pred)
    metric = dspy.Prediction(score=0.0)
    if fault == "sample":
        record = replace(record, sample_id="other")
    capture.remember(gold, pred, metric, record)
    # Same sample and score, different prediction, later attempt not adopted.
    retry = dspy.Prediction(label="C")
    capture.remember(gold, retry, dspy.Prediction(score=0.0), evaluator.evaluate(gold, retry))
    row = (
        gold,
        retry if fault == "prediction" else pred,
        dspy.Prediction(score=0.0) if fault == "metric" else metric,
    )
    capture.on_evaluate_end("eval", SimpleNamespace(results=[row]))
    event = {
        "candidate_idx": 0,
        "num_examples_evaluated": 1,
        "total_valset_size": 1,
        "scores_by_val_id": {} if fault == "coverage" else {0: float(fault == "score")},
        "outputs_by_val_id": None,
        "average_score": 0.0,
    }
    capture.on_valset_evaluated(event)
    if fault == "duplicate":
        capture.on_valset_evaluated(event)
    candidate = SimpleNamespace(
        candidate_id="0",
        validation_score=0.0,
        validation_sample_scores={"val": float(fault == "details")},
    )
    if fault is not None:
        with pytest.raises(ValueError, match="Validation capture"):
            capture.finish([candidate])
    else:
        assert capture.finish([candidate]) == {
            "0": (replace(record, candidate_id="0", rationale=None),)
        }


def test_precomputed_seed_capture_happy_path_and_live_child() -> None:
    errors = ExecutionErrorTracker()
    v1 = _make_example("v1", "first", "A")
    v2 = _make_example("v2", "second", "B")
    evaluator = SampleEvaluator(_single_target(), EvaluationPolicy())
    rec1 = evaluator.evaluate(v1, dspy.Prediction(label="A", rationale="strip me"), candidate_id="old")
    rec2 = evaluator.evaluate(v2, dspy.Prediction(label="C"), candidate_id="old")
    # Pass out of order to verify canonical reordering to sample_ids=("v1", "v2").
    capture = ValidationCapture([v1, v2], ("v1", "v2"), errors, precomputed_seed_records=(rec2, rec1))

    # Candidate 0 fires without on_evaluate_start/end and with outputs_by_val_id=None.
    capture.on_valset_evaluated(
        {
            "candidate_idx": 0,
            "num_examples_evaluated": 2,
            "total_valset_size": 2,
            "scores_by_val_id": {0: 1.0, 1: 0.0},
            "outputs_by_val_id": None,
            "average_score": 0.5,
        }
    )

    # Child candidate 1 still goes through full live Evaluate capture checks.
    capture.on_evaluate_start("eval-1", SimpleNamespace(devset=[v1, v2]), {})
    p1 = dspy.Prediction(label="A")
    p2 = dspy.Prediction(label="B")
    m1 = dspy.Prediction(score=1.0)
    m2 = dspy.Prediction(score=1.0)
    c1_r1 = evaluator.evaluate(v1, p1)
    c1_r2 = evaluator.evaluate(v2, p2)
    capture.remember(v1, p1, m1, c1_r1)
    capture.remember(v2, p2, m2, c1_r2)
    capture.on_evaluate_end("eval-1", SimpleNamespace(results=[(v1, p1, m1), (v2, p2, m2)]))
    capture.on_valset_evaluated(
        {
            "candidate_idx": 1,
            "num_examples_evaluated": 2,
            "total_valset_size": 2,
            "scores_by_val_id": {0: 1.0, 1: 1.0},
            "outputs_by_val_id": {0: p1, 1: p2},
            "average_score": 1.0,
        }
    )

    sealed = capture.finish(
        [
            SimpleNamespace(
                candidate_id="0",
                validation_score=0.5,
                validation_sample_scores={"v1": 1.0, "v2": 0.0},
            ),
            SimpleNamespace(
                candidate_id="1",
                validation_score=1.0,
                validation_sample_scores={"v1": 1.0, "v2": 1.0},
            ),
        ]
    )
    assert sealed == {
        "0": (
            replace(rec1, candidate_id="0", rationale=None),
            replace(rec2, candidate_id="0", rationale=None),
        ),
        "1": (
            replace(c1_r1, candidate_id="1", rationale=None),
            replace(c1_r2, candidate_id="1", rationale=None),
        ),
    }


@pytest.mark.parametrize(
    "fault",
    ["score", "average", "coverage", "duplicate", "pending_live", "outputs_coverage", "details"],
)
def test_precomputed_seed_capture_mismatch_fails_closed(fault: str) -> None:
    errors = ExecutionErrorTracker()
    gold = _make_example("v1", "validation", "A")
    evaluator = SampleEvaluator(_single_target(), EvaluationPolicy())
    seed_rec = evaluator.evaluate(gold, dspy.Prediction(label="A"), candidate_id="old")
    capture = ValidationCapture([gold], ("v1",), errors, precomputed_seed_records=(seed_rec,))

    if fault == "pending_live":
        capture.on_evaluate_start("eval-0", SimpleNamespace(devset=[gold]), {})
        pred = dspy.Prediction(label="A")
        metric = dspy.Prediction(score=1.0)
        capture.remember(gold, pred, metric, seed_rec)
        capture.on_evaluate_end("eval-0", SimpleNamespace(results=[(gold, pred, metric)]))

    event = {
        "candidate_idx": 0,
        "num_examples_evaluated": 1,
        "total_valset_size": 1,
        "scores_by_val_id": {} if fault == "coverage" else {0: 0.0 if fault == "score" else 1.0},
        "outputs_by_val_id": {} if fault == "outputs_coverage" else None,
        "average_score": 0.5 if fault == "average" else 1.0,
    }
    capture.on_valset_evaluated(event)
    if fault == "duplicate":
        capture.on_valset_evaluated(event)

    candidate = SimpleNamespace(
        candidate_id="0",
        validation_score=1.0,
        validation_sample_scores={"v1": 0.0 if fault == "details" else 1.0},
    )
    with pytest.raises(ValueError, match="Validation capture"):
        capture.finish([candidate])


def test_precomputed_seed_capture_init_rejects_invalid_records() -> None:
    errors = ExecutionErrorTracker()
    gold = _make_example("v1", "validation", "A")
    evaluator = SampleEvaluator(_single_target(), EvaluationPolicy())
    rec = evaluator.evaluate(gold, dspy.Prediction(label="A"), candidate_id="old")

    with pytest.raises(ValueError, match="coverage mismatch"):
        ValidationCapture([gold], ("v1",), errors, precomputed_seed_records=())
    with pytest.raises(ValueError, match="duplicate"):
        ValidationCapture([gold], ("v1",), errors, precomputed_seed_records=(rec, rec))
    with pytest.raises(ValueError, match="invalid precomputed seed score"):
        ValidationCapture(
            [gold], ("v1",), errors, precomputed_seed_records=(replace(rec, score=1.5),)
        )


def test_validation_capture_discards_aborted_batch_on_gateway_budget() -> None:
    errors = ExecutionErrorTracker()
    gold = _make_example("v1", "validation", "A")
    evaluator = SampleEvaluator(_single_target(), EvaluationPolicy())
    rec = evaluator.evaluate(gold, dspy.Prediction(label="A"), candidate_id="0")
    exhausted = False
    capture = ValidationCapture(
        [gold], ("v1",), errors, budget_exhausted=lambda: exhausted
    )

    # Candidate 0 completes and is retained.
    capture.on_evaluate_start("eval-0", SimpleNamespace(devset=[gold]), {})
    pred0 = dspy.Prediction(label="A")
    metric0 = dspy.Prediction(score=1.0)
    capture.remember(gold, pred0, metric0, rec)
    capture.on_evaluate_end("eval-0", SimpleNamespace(results=[(gold, pred0, metric0)]))
    capture.on_valset_evaluated(
        {
            "candidate_idx": 0,
            "num_examples_evaluated": 1,
            "total_valset_size": 1,
            "scores_by_val_id": {0: 1.0},
            "outputs_by_val_id": {0: pred0},
            "average_score": 1.0,
        }
    )

    # Candidate 1 aborts mid-evaluation due to gateway budget exhaustion.
    capture.on_evaluate_start("eval-1", SimpleNamespace(devset=[gold]), {})
    exhausted = True
    capture.on_evaluate_end("eval-1", None, exception=RuntimeError("budget aborted"))
    capture.on_valset_evaluated(
        {
            "candidate_idx": 1,
            "num_examples_evaluated": 1,
            "total_valset_size": 1,
            "scores_by_val_id": {0: 0.0},
            "outputs_by_val_id": {0: dspy.Prediction(label="B")},
            "average_score": 0.0,
        }
    )

    assert not errors.has_error
    candidate0 = SimpleNamespace(
        candidate_id="0",
        validation_score=1.0,
        validation_sample_scores={"v1": 1.0},
    )
    records = capture.finish([candidate0])
    assert set(records) == {"0"}
