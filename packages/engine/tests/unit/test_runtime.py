"""Unit and integration tests for _runtime.ExecutionContext, ExecutionControl, and events."""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import dspy
import pytest
from dspy.clients.engines.dummy_engine import AsyncDummyEngine, DummyEngine
from dspy.lm15 import Message, Request, Response, Usage
from dspy.utils import DummyLM
from dspy.utils.exceptions import LMError

from sprint.engine._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationDataset,
    EvaluationPolicy,
    GEPAConfig,
    RuntimeConfig,
)
from sprint.engine._evaluation import DatasetEvaluator, PredictionBatch
from sprint.engine._integrations.gepa import search as gepa_search
from sprint.engine._runtime import (
    ExecutionCancelled,
    ExecutionContext,
    ExecutionControl,
    ExecutionFailed,
    ValidationExecutionFailed,
)
from sprint.engine.events import (
    EVENT_SCHEMA_VERSION,
    CandidateValidated,
    IterationFinished,
    OptimizationEvent,
    OptimizationProgress,
    SearchStopped,
    StageEvent,
    StateChanged,
)
from sprint.engine.results import (
    PredictionInput,
    PredictionStatus,
    RuntimeStatistics,
)


class _SpyDummyEngine(DummyEngine):
    def __init__(self, owner: DummyLM, calls: list[tuple[str, Request]], role: str) -> None:
        super().__init__(owner)
        self._calls = calls
        self._role = role

    def complete(self, request: Request) -> Response:
        self._calls.append((self._role, request))
        return super().complete(request)


class SpyDummyLM(DummyLM):
    """Matches acceptance test SpyDummyLM: overrides copy() and wraps DummyEngine."""

    def __init__(
        self,
        answers: list[dict[str, Any]] | dict[str, dict[str, Any]],
        *,
        calls: list[tuple[str, Request]],
        role: str,
    ) -> None:
        super().__init__(answers)
        self._calls = calls
        self._role = role
        self._engine_spec = _SpyDummyEngine(self, calls, role)
        self._async_engine_spec = AsyncDummyEngine(self._engine_spec)

    def copy(self, **kwargs: Any) -> SpyDummyLM:
        copied = super().copy(**kwargs)
        copied._calls = self._calls
        copied._role = self._role
        copied._engine_spec = _SpyDummyEngine(copied, self._calls, self._role)
        copied._async_engine_spec = AsyncDummyEngine(copied._engine_spec)
        return copied


class RecordingDummyLM(DummyLM):
    """Matches GEPA contract test RecordingDummyLM: monkey-patches _complete_messages."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        super().__init__(responses)
        self.recorded_messages: list[Any] = []
        orig_complete = self._engine_spec._complete_messages

        def _wrapped(messages: Any) -> Response:
            self.recorded_messages.append(messages)
            return orig_complete(messages)

        self._engine_spec._complete_messages = _wrapped


def _row(sample_id: str, review: str, label: str, synopsis: str = "") -> dspy.Example:
    return dspy.Example(
        sample_id=sample_id,
        review=review,
        synopsis=synopsis,
        label=label,
    ).with_inputs("review", "synopsis")


# ---------------------------------------------------------------------------
# ExecutionControl tests
# ---------------------------------------------------------------------------


def test_execution_control_run_id_single_use_and_transitions() -> None:
    auto = ExecutionControl()
    assert isinstance(auto.run_id, str) and auto.run_id.strip()
    assert auto.stop_requested is False
    assert auto.cancel_requested is False

    explicit_pos = ExecutionControl("custom-run-1")
    assert explicit_pos.run_id == "custom-run-1"
    explicit_kw = ExecutionControl(run_id="custom-run-2")
    assert explicit_kw.run_id == "custom-run-2"

    with pytest.raises(AttributeError):
        explicit_pos.run_id = "other"  # type: ignore[misc]
    with pytest.raises(ValueError):
        ExecutionControl("   ")

    # Unbound control rejects stop_search, accepts cancel
    unbound = ExecutionControl("u-1")
    assert unbound.request_stop_search() is False
    assert unbound.request_cancel() is True
    assert unbound.request_cancel() is False
    assert unbound.cancel_requested is True

    # Bound evaluate-mode control rejects stop_search
    eval_ctrl = ExecutionControl("eval-1")
    eval_ctx = ExecutionContext(control=eval_ctrl, mode="evaluate")
    assert eval_ctrl.request_stop_search() is False
    assert eval_ctrl.stop_requested is False
    # Single-use: cannot reuse on a second ExecutionContext
    with pytest.raises(ValueError, match="already bound"):
        ExecutionContext(control=eval_ctrl)
    eval_ctx.finish()
    # After terminal adjudication, cancel returns False
    assert eval_ctrl.request_cancel() is False

    # Search/run mode: stop_search accepted, duplicate False, upgrade to cancel allowed, reverse disallowed
    run_ctrl = ExecutionControl("run-1")
    run_ctx = ExecutionContext(control=run_ctrl, mode="run")
    assert run_ctrl.request_stop_search() is True
    assert run_ctrl.stop_requested is True
    assert run_ctrl.request_stop_search() is False
    assert run_ctrl.request_cancel() is True
    assert run_ctrl.cancel_requested is True
    assert run_ctrl.request_cancel() is False
    with pytest.raises(ExecutionCancelled):
        run_ctx.check()

    # Cancel first -> stop_search rejected
    cancel_first = ExecutionControl("run-2")
    ExecutionContext(control=cancel_first, mode="search")
    assert cancel_first.request_cancel() is True
    assert cancel_first.request_stop_search() is False


# ---------------------------------------------------------------------------
# Lazy isolated LM instrumentation and mutability
# ---------------------------------------------------------------------------


def test_lazy_isolated_lm_preserves_dummy_script_spy_and_recording_without_mutation() -> None:
    spy_calls: list[tuple[str, Request]] = []
    spy_task = SpyDummyLM([{"label": "A"}, {"label": "B"}], calls=spy_calls, role="task")
    rec_refl = RecordingDummyLM([{"new_instruction": "Rule 1"}])

    orig_task_engine = spy_task.engine
    orig_task_cache = spy_task.cache
    orig_task_retries = spy_task.num_retries
    orig_refl_engine = rec_refl.engine

    ctx = ExecutionContext(
        task_lm=spy_task,
        reflection_lm=rec_refl,
        task_adapter=dspy.JSONAdapter(),
    )

    # Lazy: accessing raw state has not bound yet until property is read
    assert ctx._bound_task_lm is None
    assert ctx._bound_reflection_lm is None

    bound_task = ctx.task_lm
    bound_refl = ctx.reflection_lm
    assert bound_task is not spy_task
    assert bound_refl is not rec_refl
    assert ctx.task_lm is bound_task
    assert ctx.reflection_lm is bound_refl

    # Caller templates remain completely unmutated
    assert spy_task.engine is orig_task_engine
    assert spy_task.cache == orig_task_cache
    assert spy_task.num_retries == orig_task_retries
    assert rec_refl.engine is orig_refl_engine
    assert bound_task.cache is False
    assert bound_task.num_retries == 0
    assert bound_refl.cache is False
    assert bound_refl.num_retries == 0

    # Executing via predict preserves SpyDummyLM script and spy calls
    program = dspy.Predict("review, synopsis -> label")
    p1 = ctx.predict(program, _row("s1", "first", "A"))
    p2 = ctx.predict(program, _row("s2", "second", "B"))
    assert p1.label == "A"
    assert p2.label == "B"
    assert len(spy_calls) == 2
    assert [role for role, _ in spy_calls] == ["task", "task"]
    assert spy_task.history == []

    # Executing via reflection_lm preserves RecordingDummyLM monkey-patch
    with dspy.context(lm=bound_refl, adapter=dspy.JSONAdapter(), disable_history=True, trace=[]):
        out = dspy.Predict("prompt -> new_instruction")(prompt="improve")
    assert out.new_instruction == "Rule 1"
    assert len(rec_refl.recorded_messages) == 1
    assert rec_refl.history == []

    stats = ctx.statistics()
    assert isinstance(stats, RuntimeStatistics)
    assert stats.task_requests == 2
    assert stats.reflection_requests == 1
    assert len(stats.attempts) == 3

    # Mutability of .task_lm, .reflection_lm, .task_adapter
    replacement = DummyLM([{"label": "C"}])
    ctx.task_lm = replacement
    assert ctx._bound_task_lm is None  # Still lazy after mutation!
    p3 = ctx.predict(program, _row("s3", "third", "C"))
    assert p3.label == "C"
    assert ctx.statistics().task_requests == 3

    new_adapter = dspy.ChatAdapter()
    ctx.task_adapter = new_adapter
    assert ctx.task_adapter is new_adapter

    ctx.reflection_lm = None
    assert ctx.reflection_lm is None


def test_dummy_lm_dict_mode_and_failed_engine_attempt_accounting() -> None:
    dict_lm = DummyLM({"apple": {"label": "A"}, "banana": {"label": "B"}})
    ctx = ExecutionContext(task_lm=dict_lm, task_adapter=dspy.JSONAdapter())
    prog = dspy.Predict("review, synopsis -> label")
    assert ctx.predict(prog, _row("s1", "banana review", "B")).label == "B"
    assert ctx.predict(prog, _row("s2", "apple review", "A")).label == "A"
    assert ctx.statistics().task_requests == 2

    class _FlakyEngine:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, request: Request) -> Response:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient engine crash")
            return Response(
                id="prov-2",
                model="response-alias",
                message=Message.assistant('{"label": "A"}'),
                finish_reason="stop",
                usage=Usage(input_tokens=12, output_tokens=3),
            )

    flaky_lm = dspy.LM("offline/flaky", engine=_FlakyEngine(), cache=False, num_retries=0)
    ctx2 = ExecutionContext(task_lm=flaky_lm, task_adapter=dspy.JSONAdapter())
    with pytest.raises(LMError):
        ctx2.predict(prog, _row("s1", "r1", "A"))
    # Detected fatal engine error is raised at context.check() even if caller swallowed it
    with pytest.raises(ExecutionFailed) as fatal_info:
        ctx2.check()
    assert fatal_info.value.code == "MODEL"

    stats2 = ctx2.statistics()
    assert stats2.task_requests == 1
    assert len(stats2.attempts) == 1
    assert stats2.attempts[0].outcome == "error"
    from sprint.engine.gateway import TokenUsage

    assert stats2.attempts[0].usage == TokenUsage()

    # Second run using the same template LM succeeds cleanly with isolated context
    ctx3 = ExecutionContext(task_lm=flaky_lm, task_adapter=dspy.JSONAdapter())
    assert ctx3.predict(prog, _row("s2", "r2", "A")).label == "A"
    stats3 = ctx3.statistics()
    assert stats3.task_requests == 1
    assert len(stats3.attempts) == 1
    assert stats3.attempts[0].outcome == "ok"
    assert stats3.attempts[0].usage == TokenUsage(input_tokens=12, output_tokens=3)
    assert stats3.attempts[0].model == stats2.attempts[0].model == "offline/flaky"
    assert stats3.attempts[0].response_model == "response-alias"


# ---------------------------------------------------------------------------
# Concurrent per-thread dspy.context isolation
# ---------------------------------------------------------------------------


def test_predict_uses_isolated_per_thread_dspy_context() -> None:
    gate = threading.Barrier(2, timeout=5.0)
    parent_lm = dspy.settings.lm

    class _BarrierProgram(dspy.Module):
        def __init__(self, *, fail: bool = False) -> None:
            super().__init__()
            self._predict = dspy.Predict("review, synopsis -> label")
            self._fail = fail

        def forward(self, review: str, synopsis: str = "") -> dspy.Prediction:
            lm_before = dspy.settings.lm
            gate.wait()
            out = self._predict(review=review, synopsis=synopsis)
            gate.wait()
            assert dspy.settings.lm is lm_before
            if self._fail:
                raise RuntimeError("worker failure")
            return out

    ctx1 = ExecutionContext(task_lm=DummyLM([{"label": "A"}]), task_adapter=dspy.JSONAdapter())
    ctx2 = ExecutionContext(task_lm=DummyLM([{"label": "B"}]), task_adapter=dspy.JSONAdapter())

    def _run(ctx: ExecutionContext, fail: bool) -> str:
        try:
            pred = ctx.predict(_BarrierProgram(fail=fail), _row("s1", "hello", "A"))
            return str(pred.label)
        except RuntimeError:
            return "failed"

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run, ctx1, False)
        f2 = pool.submit(_run, ctx2, True)
        assert f1.result(timeout=10.0) == "A"
        assert f2.result(timeout=10.0) == "failed"

    assert dspy.settings.lm is parent_lm
    assert ctx1.statistics().task_requests == 1
    assert ctx2.statistics().task_requests == 1


# ---------------------------------------------------------------------------
# Lifecycle, events, nonfatal event handler, fail/finish semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entered", [False, True])
def test_optimization_started_reports_zero_new_scores_for_reused_seed(entered: bool) -> None:
    events: list[OptimizationEvent] = []
    ctx = ExecutionContext(mode="search", event_handler=events.append)
    if entered:
        ctx.enter_phase("SEARCHING")
        assert events[-1].payload.search.metric_calls == 0
    events.clear()
    ctx.emit("optimization_started", metric_calls=0, max_metric_calls=6)
    ctx.emit("candidate_validated", candidate_id="0", evaluated=10, total=10)
    snapshots = [event.payload.search for event in events if event.kind == "PROGRESS"]
    assert [(s.candidate_count, s.metric_calls, s.max_metric_calls) for s in snapshots] == [
        (0, 0, 6), (1, 0, 6)
    ]
    ctx.emit("budget_updated", metric_calls=2)
    ctx.finish()
    terminal = events[-2].payload.search
    assert (terminal.metric_calls, terminal.max_metric_calls) == (2, 6)


def test_events_sequence_canonical_payloads_and_nonfatal_handler() -> None:
    received: list[OptimizationEvent] = []

    def handler(event: OptimizationEvent) -> None:
        received.append(event)

    ctx = ExecutionContext(
        task_lm=DummyLM([]),
        reflection_lm=DummyLM([]),
        event_handler=handler,
        mode="search",
    )
    ctx.emit("optimization_started", trainset_size=1, valset_size=1)
    ctx.emit(
        "candidate_validated",
        iteration=0,
        candidate_id="0",
        parent_ids=(),
        validation_score=0.75,
        evaluated=1,
        total=1,
    )
    ctx.emit(
        "iteration_finished",
        iteration=1,
        branch="REFLECTION",
        outcome="ACCEPTED",
        parent_ids=("0",),
        candidate_id="1",
        old_score=0.0,
        new_score=1.0,
        metric_calls=4,
    )
    ctx.emit("search_stopped", reason="BUDGET", metric_calls=4, candidate_count=2)
    ctx.emit("search_advisory", code="OBJECTIVES_NOT_VOTING", objective_count=1)
    ctx.finish()

    # Post-terminal emit is ignored
    seq_at_end = received[-1].seq
    ctx.emit("late_noise", x=1)
    assert received[-1].seq == seq_at_end

    assert [e.seq for e in received] == list(range(1, len(received) + 1))
    assert all(e.schema_version == EVENT_SCHEMA_VERSION for e in received)
    assert all(e.run_id == ctx.run_id for e in received)

    kinds = [e.kind for e in received]
    assert kinds[0] == "STATE_CHANGED"
    assert isinstance(received[0].payload, StateChanged)
    assert received[0].payload.previous is None
    assert received[0].state == "VALIDATING"

    assert any(e.kind == "CANDIDATE_VALIDATED" and isinstance(e.payload, CandidateValidated) for e in received)
    assert any(e.kind == "ITERATION_FINISHED" and isinstance(e.payload, IterationFinished) for e in received)
    assert any(e.kind == "SEARCH_STOPPED" and isinstance(e.payload, SearchStopped) for e in received)
    assert any(e.kind == "SEARCH_ADVISORY" and isinstance(e.payload, StageEvent) for e in received)

    # Terminal events: final PROGRESS followed by terminal STATE_CHANGED
    assert received[-2].kind == "PROGRESS"
    assert isinstance(received[-2].payload, OptimizationProgress)
    assert received[-1].kind == "STATE_CHANGED"
    assert received[-1].state == "SUCCEEDED"
    assert isinstance(received[-1].payload, StateChanged)
    assert received[-1].payload.previous == "SEARCHING"

    # Nonfatal event handler failure across full lifecycle
    def broken_handler(_event: OptimizationEvent) -> None:
        raise RuntimeError("downstream webhook offline")

    ctx_broken = ExecutionContext(event_handler=broken_handler, mode="evaluate")
    ctx_broken.emit("custom_stage", count=3)
    ctx_broken.finish()
    assert len(ctx_broken.event_errors) >= 3
    assert all("RuntimeError" in item for item in ctx_broken.event_errors)


def test_fail_returns_exception_and_finish_adjudicates_cancel_before_success() -> None:
    events: list[OptimizationEvent] = []
    ctx = ExecutionContext(event_handler=events.append, mode="evaluate")
    ctx.enter_phase("EVALUATING")

    raw = RuntimeError("program crashed")
    returned = ctx.fail(raw)
    assert isinstance(returned, ExecutionFailed)
    assert returned.run_id == ctx.run_id
    assert returned.phase == "EVALUATING"
    assert returned.code == "PROGRAM"
    assert ctx.state == "FAILED"

    # Second fail call does not emit duplicate terminal STATE_CHANGED
    terminal_count = sum(1 for e in events if e.kind == "STATE_CHANGED" and e.state == "FAILED")
    assert terminal_count == 1
    ctx.fail(RuntimeError("secondary"))
    assert sum(1 for e in events if e.kind == "STATE_CHANGED" and e.state == "FAILED") == 1

    # Cannot finish an already FAILED context
    with pytest.raises(RuntimeError, match="terminal state"):
        ctx.finish()

    # Cancel registered right before finish() prevents reporting SUCCEEDED
    ctrl = ExecutionControl("late-cancel")
    ctx_cancel = ExecutionContext(control=ctrl, mode="evaluate")
    ctx_cancel.enter_phase("EVALUATING")
    assert ctrl.request_cancel() is True
    with pytest.raises(ExecutionCancelled) as exc_info:
        ctx_cancel.finish()
    assert exc_info.value.run_id == "late-cancel"
    assert ctx_cancel.state == "CANCELLED"
    assert ctrl.request_cancel() is False


# ---------------------------------------------------------------------------
# Public DatasetEvaluator replay & live evaluation (REAL _runtime, no mocks)
# ---------------------------------------------------------------------------


def test_public_replay_preserves_value_errors_and_zero_lm_requests() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    evaluator = DatasetEvaluator(targets=(target,), evaluation=EvaluationPolicy())

    one_row = EvaluationDataset(examples=(_row("s1", "hello", "A"),), split="test")
    two_rows = EvaluationDataset(
        examples=(_row("s1", "hello", "A"), _row("s2", "world", "B")),
        split="test",
    )

    bad_cases = (
        (one_row, (PredictionInput("s1", None, PredictionStatus.VALID),)),
        (one_row, (PredictionInput("s1", dspy.Prediction(label="Z"), PredictionStatus.VALID),)),
        (one_row, (PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.FORMAT_ERROR),)),
        (two_rows, (PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),)),
        (
            one_row,
            (
                PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),
                PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),
            ),
        ),
        (one_row, (PredictionInput("unknown", dspy.Prediction(label="A"), PredictionStatus.VALID),)),
        (
            EvaluationDataset(examples=(_row("s1", "hello", "UNKNOWN"),), split="test"),
            (PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),),
        ),
    )

    for ds, preds in bad_cases:
        with pytest.raises(ValueError) as exc_info:
            evaluator.evaluate_predictions(dataset=ds, predictions=preds)
        assert isinstance(exc_info.value, ValidationExecutionFailed)
        assert isinstance(exc_info.value, ExecutionFailed)
        assert exc_info.value.code == "VALIDATION"

    # Valid replay succeeds with 0 task/reflection requests
    report = evaluator.evaluate_predictions(
        dataset=two_rows,
        predictions=(
            PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),
            PredictionInput("s2", dspy.Prediction(label="A"), PredictionStatus.VALID),
        ),
    )
    assert report.prediction_source == "replay"
    assert math.isclose(report.exact_match_accuracy, 0.5)
    assert report.runtime_statistics == RuntimeStatistics(
        task_requests=0, reflection_requests=0, attempts=()
    )


def test_real_dataset_evaluator_live_eval_sink_error_and_cancellation() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    dataset = EvaluationDataset(
        examples=(
            _row("t1", "review-alpha", "A"),
            _row("t2", "review-beta", "B"),
            _row("t3", "review-gamma", "C"),
        ),
        split="test",
        version="v1",
    )

    calls: list[tuple[str, Request]] = []
    # Workers may reach the model in either order. Bind answers to inputs.
    lm = SpyDummyLM(
        {
            "review-alpha": {"label": "A"},
            "review-beta": {"label": "B"},
            "review-gamma": {"label": "C"},
        },
        calls=calls,
        role="task",
    )
    events: list[OptimizationEvent] = []
    evaluator = DatasetEvaluator(
        targets=(target,),
        task_lm=lm,
        task_adapter=dspy.JSONAdapter(),
        runtime=RuntimeConfig(num_threads=1, evaluation_num_threads=2),
        event_handler=events.append,
        batch_size=2,
    )
    report = evaluator.evaluate(
        program=dspy.Predict("review, synopsis -> label"),
        dataset=dataset,
        candidate_ref=("search-1", "1"),
    )
    assert math.isclose(report.exact_match_accuracy, 1.0)
    assert report.records is not None
    assert [record.sample_id for record in report.records] == ["t1", "t2", "t3"]
    assert len(calls) == 3
    assert report.runtime_statistics.task_requests == 3
    assert report.runtime_statistics.reflection_requests == 0
    assert len(report.runtime_statistics.attempts) == 3
    assert events[-1].kind == "STATE_CHANGED" and events[-1].state == "SUCCEEDED"

    # Pre-cancelled control -> zero LM calls, raises ExecutionCancelled
    cancel_calls: list[tuple[str, Request]] = []
    cancel_ctrl = ExecutionControl("eval-cancel-1")
    assert cancel_ctrl.request_cancel() is True
    cancel_eval = DatasetEvaluator(
        targets=(target,),
        task_lm=SpyDummyLM([{"label": "A"}], calls=cancel_calls, role="task"),
        task_adapter=dspy.JSONAdapter(),
    )
    with pytest.raises(ExecutionCancelled) as exc_info:
        cancel_eval.evaluate(
            program=dspy.Predict("review, synopsis -> label"),
            dataset=dataset,
            control=cancel_ctrl,
        )
    assert exc_info.value.run_id == "eval-cancel-1"
    assert cancel_calls == []

    # Sink I/O failure -> ExecutionFailed(code="DELIVERY")
    class _BrokenSink:
        def write(self, batch: PredictionBatch) -> None:
            raise OSError("disk full")

    sink_eval = DatasetEvaluator(
        targets=(target,),
        task_lm=DummyLM([{"label": x} for x in "ABC"]),
        task_adapter=dspy.JSONAdapter(),
        prediction_sink=_BrokenSink(),
        batch_size=2,
    )
    with pytest.raises(ExecutionFailed) as fail_info:
        sink_eval.evaluate(program=dspy.Predict("review, synopsis -> label"), dataset=dataset)
    assert fail_info.value.code == "DELIVERY"


# ---------------------------------------------------------------------------
# Real GEPA search integration with real ExecutionContext
# ---------------------------------------------------------------------------


def test_gepa_search_with_real_execution_context_and_cooperative_stop() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    task = ClassificationTask(
        program=dspy.Predict("review, synopsis -> label"),
        targets=(target,),
        dataset=Dataset(
            train=[_row("tr-1", "还是前一本好。", "C")],
            validation=[_row("val-1", "《山路》的插图好。", "A")],
        ),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=4,
            reflection_minibatch_size=1,
            use_merge=False,
            seed=0,
        ),
    )

    calls: list[tuple[str, Request]] = []
    task_lm = SpyDummyLM([{"label": x} for x in "AACA"], calls=calls, role="task")
    refl_lm = SpyDummyLM(
        [{"new_instruction": "先判断原文是否自足。"}],
        calls=calls,
        role="reflection",
    )
    events: list[OptimizationEvent] = []
    ctx = ExecutionContext(
        task_lm=task_lm,
        reflection_lm=refl_lm,
        task_adapter=dspy.JSONAdapter(),
        runtime=RuntimeConfig(num_threads=1),
        event_handler=events.append,
        mode="search",
    )

    result = gepa_search(task, ctx)
    ctx.finish()
    assert len(result.candidates) == 2
    assert [role for role, _ in calls] == ["task", "task", "reflection", "task", "task"]
    assert result.runtime_statistics.task_requests == 4
    assert result.runtime_statistics.reflection_requests == 1
    assert len(result.runtime_statistics.attempts) == 5
    assert events[-1].kind == "STATE_CHANGED" and events[-1].state == "SUCCEEDED"

    # Cooperative stop_search via ExecutionControl after seed validation
    stop_ctrl = ExecutionControl("search-stop-1")
    stop_calls: list[tuple[str, Request]] = []

    def stop_on_seed(event: OptimizationEvent) -> None:
        if (
            event.kind == "CANDIDATE_VALIDATED"
            and isinstance(event.payload, CandidateValidated)
            and event.payload.candidate_id == "0"
        ):
            stop_ctrl.request_stop_search()

    stop_ctx = ExecutionContext(
        task_lm=SpyDummyLM([{"label": "A"}], calls=stop_calls, role="task"),
        reflection_lm=SpyDummyLM([], calls=stop_calls, role="reflection"),
        task_adapter=dspy.JSONAdapter(),
        runtime=RuntimeConfig(num_threads=1),
        control=stop_ctrl,
        event_handler=stop_on_seed,
        mode="search",
    )
    stopped = gepa_search(
        ClassificationTask(
            program=dspy.Predict("review, synopsis -> label"),
            targets=(target,),
            dataset=task.dataset,
            evaluation=task.evaluation,
            optimizer=GEPAConfig(max_metric_calls=20, reflection_minibatch_size=1),
        ),
        stop_ctx,
    )
    assert len(stopped.candidates) == 1
    assert stopped.statistics.stop_reason == "REQUESTED"
    assert stopped.runtime_statistics.task_requests == 1
    assert stopped.runtime_statistics.reflection_requests == 0


# ---------------------------------------------------------------------------
# Review fixes: prepare_success, swallowed fatal check, trace/history isolation
# ---------------------------------------------------------------------------


def test_prepare_success_bars_controls_handles_redelivery_and_commit_failure() -> None:
    # 1. Normal prepare_success bars cancel and stop while committing, then finish succeeds
    ctrl = ExecutionControl("prep-ok")
    events: list[OptimizationEvent] = []
    ctx = ExecutionContext(control=ctrl, event_handler=events.append, mode="run")
    ctx.enter_phase("SEARCHING")
    ctx.prepare_success()
    assert ctrl.request_cancel() is False
    assert ctrl.request_stop_search() is False
    ctx.finish()
    assert ctx.state == "SUCCEEDED"
    # Idempotent finish() after success never raises or contradicts committed result
    ctx.finish()
    assert events[-1].kind == "STATE_CHANGED" and events[-1].state == "SUCCEEDED"

    # 2. prepare_success() raises ExecutionCancelled if already cancelled
    ctrl_cancel = ExecutionControl("prep-cancel")
    ctx_cancel = ExecutionContext(control=ctrl_cancel, mode="evaluate")
    assert ctrl_cancel.request_cancel() is True
    with pytest.raises(ExecutionCancelled):
        ctx_cancel.prepare_success()

    # 3. prepare_success() raises ExecutionFailed if fatal error was recorded (fatal > cancel)
    ctrl_fatal = ExecutionControl("prep-fatal")
    ctx_fatal = ExecutionContext(control=ctrl_fatal, mode="evaluate")
    scope = ctx_fatal.scope("EVALUATING", "task")
    scope.record_failure(RuntimeError("swallowed provider crash"))
    ctrl_fatal.request_cancel()
    with pytest.raises(ExecutionFailed) as fatal_exc:
        ctx_fatal.prepare_success()
    assert fatal_exc.value.code == "MODEL"

    # 4. Idempotent redelivery (committed=True) ignores late cancellation; finish() succeeds
    ctrl_redeliver = ExecutionControl("prep-redeliver")
    assert ctrl_redeliver.request_cancel() is True
    ctx_redeliver = ExecutionContext(control=ctrl_redeliver, mode="search")
    ctx_redeliver.prepare_success(committed=True)
    assert ctrl_redeliver.request_cancel() is False
    assert ctrl_redeliver.request_stop_search() is False
    ctx_redeliver.check()  # Does not contradict already-committed result
    ctx_redeliver.finish()
    assert ctx_redeliver.state == "SUCCEEDED"

    # 5. Commit failure AFTER prepare_success() still allows fail() to record FAILED
    ctrl_commit_err = ExecutionControl("prep-commit-fail")
    err_events: list[OptimizationEvent] = []
    ctx_commit_err = ExecutionContext(
        control=ctrl_commit_err, event_handler=err_events.append, mode="evaluate"
    )
    ctx_commit_err.enter_phase("EVALUATING")
    ctx_commit_err.prepare_success()
    assert ctrl_commit_err.request_cancel() is False
    wrapped = ctx_commit_err.fail(OSError("CAS storage unreachable"))
    assert isinstance(wrapped, ExecutionFailed)
    assert wrapped.code == "DELIVERY"
    assert ctx_commit_err.state == "FAILED"
    assert err_events[-1].kind == "STATE_CHANGED" and err_events[-1].state == "FAILED"


def test_predict_isolates_shared_dspy_trace_and_global_history() -> None:
    from dspy.clients.base_lm import GLOBAL_HISTORY

    shared_trace: list[Any] = []
    global_trace_before = list(dspy.settings.trace)
    history_before = len(GLOBAL_HISTORY)
    lm = DummyLM([{"label": "A"}])
    ctx = ExecutionContext(task_lm=lm, task_adapter=dspy.JSONAdapter())
    program = dspy.Predict("review, synopsis -> label")

    with dspy.context(trace=shared_trace, disable_history=False):
        pred = ctx.predict(program, _row("test-secret", "TEST_SECRET_INPUT", "A"))
        assert pred.label == "A"
        assert shared_trace == []

    assert dspy.settings.trace == global_trace_before
    assert all("TEST_SECRET_INPUT" not in str(item) for item in dspy.settings.trace)
    assert len(GLOBAL_HISTORY) == history_before
    assert lm.history == []
    assert program.history == []


def test_active_candidate_rebinds_and_restores_sample_context_on_failure() -> None:
    ctx = ExecutionContext(task_lm=DummyLM([{"label": "A"}] * 3))
    program = dspy.Predict("review, synopsis -> label")
    ctx.enter_phase("EVALUATING")
    first = ctx.task_lm
    for candidate in ("0", "1"):
        ctx.set_active_evaluation(candidate)
        ctx.predict(program, _row("same-id", "input", "A"))
        assert ctx.task_lm is not first
        first = ctx.task_lm
    assert [(a.candidate_id, a.sample_id) for a in ctx.statistics().attempts] == [
        ("0", "same-id"), ("1", "same-id"),
    ]

    def fail(**kwargs: Any) -> None:
        raise RuntimeError("failed in worker")

    with pytest.raises(RuntimeError, match="failed in worker"):
        ctx.predict(fail, _row("failed-id", "input", "A"))
    with dspy.context(lm=ctx.task_lm, adapter=dspy.JSONAdapter(), disable_history=True, trace=[]):
        program(review="outside", synopsis="")
    assert ctx.statistics().attempts[-1].sample_id is None
    ctx.finish()
