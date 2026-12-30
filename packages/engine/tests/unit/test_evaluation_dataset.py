"""Unit tests for DatasetEvaluator, replay, prediction sink, and concurrent evaluation."""

from __future__ import annotations

import math
import sys
import threading
import types
from typing import Any

import dspy
import pytest
from dspy.clients.base_lm import BaseLM
from dspy.lm15 import Message, Response, TextPart, Usage
from dspy.utils import DummyLM

from sprint.engine._contracts import (
    ClassificationTarget,
    EvaluationDataset,
    EvaluationPolicy,
    ModelProfile,
    RuntimeConfig,
)
from sprint.engine._evaluation import (
    DatasetEvaluator,
    PredictionBatch,
    prediction_input_from_record,
    verify_reused_validation_records,
)
from sprint.engine._runtime import ExecutionFailed
from sprint.engine.gateway import EndpointConfig, GatewayConfig, ModelCallExchange, ModelGateway
from sprint.engine.metrics import (
    Accuracy,
    MacroF1,
    Precision,
    Recall,
    compare_reports,
    records_digest,
)
from sprint.engine.program import (
    ClassificationJSONAdapter,
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
)
from sprint.engine.results import (
    PredictionInput,
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
)
from sprint.engine.scoring import MatrixScorer

REVIEW_MATRIX = {
    "A": {"A": 1, "B": 0.6, "C": 0.4},
    "B": {"A": 0, "B": 1, "C": 0.5},
    "C": {"A": 0, "B": 0.5, "C": 1},
}


class CancelledError(RuntimeError):
    pass


class WrappedFailure(RuntimeError):
    pass


class FakeExecutionContext:
    """Test double matching the _runtime.ExecutionContext contract."""

    def __init__(
        self,
        *,
        run_id: str = "eval-run-1",
        task_lm: Any = None,
        task_adapter: Any = None,
        runtime: RuntimeConfig | None = None,
        control: Any = None,
        event_handler: Any = None,
        predict_fn: Any = None,
        cancel_after_checks: int | None = None,
    ) -> None:
        self.run_id = run_id
        self.task_lm = task_lm
        self.task_adapter = task_adapter
        self.runtime = runtime
        self.control = control
        self.event_handler = event_handler
        self._predict_fn = predict_fn
        self._cancel_after_checks = cancel_after_checks
        self._lock = threading.Lock()
        self.check_calls = 0
        self.predict_calls: list[str] = []
        self.finished = False
        self.failed_with: list[Exception] = []

    def check(self) -> None:
        with self._lock:
            self.check_calls += 1
            if (
                self._cancel_after_checks is not None
                and self.check_calls >= self._cancel_after_checks
            ):
                raise CancelledError("execution cancelled")

    def predict(self, program: Any, row: dspy.Example) -> dspy.Prediction:
        with self._lock:
            self.predict_calls.append(row["sample_id"])
        if self._predict_fn is not None:
            return self._predict_fn(program, row)
        return program(**row.inputs())

    def statistics(self) -> RuntimeStatistics:
        with self._lock:
            n = len(self.predict_calls)
        return RuntimeStatistics(task_requests=n, reflection_requests=0, attempts=tuple(range(n)))

    def finish(self) -> None:
        self.finished = True

    def fail(self, exc: Exception) -> Exception:
        self.failed_with.append(exc)
        if isinstance(exc, CancelledError):
            return exc
        return WrappedFailure(f"wrapped: {exc}")


class IdempotentSink:
    """In-memory sink matching prediction-delivery.mdx batch/row ownership rules."""

    def __init__(self, *, fail_on_batch: int | None = None, lose_ack_once: bool = False) -> None:
        self._lock = threading.Lock()
        self.batches: dict[tuple[str, str, int], PredictionBatch] = {}
        self.rows: dict[tuple[str, str, str], PredictionRecord] = {}
        self.write_attempts = 0
        self._fail_on_batch = fail_on_batch
        self._lose_ack_once = lose_ack_once

    def _commit_once(self, batch: PredictionBatch) -> None:
        key = (batch.run_id, batch.candidate_id, batch.batch_index)
        with self._lock:
            self.write_attempts += 1
            if self._fail_on_batch is not None and batch.batch_index == self._fail_on_batch:
                raise OSError(f"sink failure on batch {batch.batch_index}")
            if key in self.batches:
                if self.batches[key] != batch:
                    raise ValueError("conflicting replay")
                return
            pending = {(batch.run_id, batch.candidate_id, r.sample_id): r for r in batch.records}
            if not batch.records or len(pending) != len(batch.records) or (
                self.rows.keys() & pending.keys()
            ):
                raise ValueError("invalid row ownership")
            self.rows.update(pending)
            self.batches[key] = batch
            if self._lose_ack_once:
                self._lose_ack_once = False
                raise TimeoutError("reply lost after commit")

    def write(self, batch: PredictionBatch) -> None:
        try:
            self._commit_once(batch)
        except TimeoutError:
            self._commit_once(batch)

    def ordered_records(self, run_id: str, candidate_id: str) -> tuple[PredictionRecord, ...]:
        matched = sorted(
            (idx, batch)
            for (rid, cid, idx), batch in self.batches.items()
            if rid == run_id and cid == candidate_id
        )
        return tuple(rec for _idx, batch in matched for rec in batch.records)


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    created: list[FakeExecutionContext],
    *,
    predict_fn: Any = None,
    cancel_after_checks: int | None = None,
) -> None:
    module = types.ModuleType("sprint.engine._runtime")

    def factory(**kwargs: Any) -> FakeExecutionContext:
        ctx = FakeExecutionContext(
            run_id=f"run-{len(created) + 1}",
            predict_fn=predict_fn,
            cancel_after_checks=cancel_after_checks,
            **kwargs,
        )
        created.append(ctx)
        return ctx

    module.ExecutionContext = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sprint.engine._runtime", module)


def _make_six_sample_dataset() -> EvaluationDataset:
    rows = tuple(
        dspy.Example(
            sample_id=sid,
            entity_ids={"collection_id": f"c{i}"},
            review=f"review-{sid}",
            label=g,
        ).with_inputs("review")
        for i, (sid, g) in enumerate(zip(("r1", "r2", "r3", "r4", "r5", "r6"), "AAABCC", strict=True))
    )
    return EvaluationDataset(examples=rows, split="test", version="reviews-v1", group_by=("collection_id",))


def test_replay_six_samples_shuffled_two_policies_and_no_lm_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[FakeExecutionContext] = []

    def forbid_predict(_program: Any, _row: Any) -> dspy.Prediction:
        raise AssertionError("predict must never be called during replay")

    _install_fake_runtime(monkeypatch, created, predict_fn=forbid_predict)

    target = ClassificationTarget("completeness", ("A", "B", "C"))
    dataset = _make_six_sample_dataset()
    shuffled_inputs = [
        PredictionInput("r3", None, PredictionStatus.INVALID_OUTPUT),
        PredictionInput("r2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("r6", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("r1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("r4", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("r5", dspy.Prediction(label="C"), PredictionStatus.VALID),
    ]

    exact_eval = DatasetEvaluator(
        targets=(target,),
        evaluation=EvaluationPolicy(additional_metrics=(MacroF1(target),)),
        task_lm="should-not-be-bound",
        task_adapter="should-not-be-bound",
    )
    exact_report = exact_eval.evaluate_predictions(
        dataset=dataset,
        predictions=shuffled_inputs,
        candidate_ref=("search-9", "3"),
    )

    assert len(created) == 1
    ctx = created[0]
    assert ctx.task_lm is None
    assert ctx.task_adapter is None
    assert ctx.predict_calls == []
    assert ctx.finished is True

    assert exact_report.run_id == "run-1"
    assert exact_report.search_run_id == "search-9"
    assert exact_report.candidate_id == "3"
    assert exact_report.prediction_source == "replay"
    assert exact_report.runtime_statistics.task_requests == 0
    assert math.isclose(exact_report.valid_output_rate, 5 / 6)
    assert math.isclose(exact_report.exact_match_accuracy, 2 / 6)
    assert math.isclose(exact_report.mean_score, 2 / 6)
    assert exact_report.records is not None
    assert tuple(r.sample_id for r in exact_report.records) == ("r1", "r2", "r3", "r4", "r5", "r6")

    matrix_eval = DatasetEvaluator(
        targets=(target,),
        evaluation=EvaluationPolicy(scorers={target.name: MatrixScorer(REVIEW_MATRIX)}),
    )
    matrix_report = matrix_eval.evaluate_predictions(dataset=dataset, predictions=shuffled_inputs[::-1])
    assert math.isclose(matrix_report.mean_score, 3.1 / 6)
    assert matrix_report.targets["completeness"].confusion_matrix == (
        exact_report.targets["completeness"].confusion_matrix
    )
    assert matrix_report.search_run_id is None
    assert matrix_report.candidate_id == "0"


def test_replay_validation_rejects_broken_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[FakeExecutionContext] = []
    _install_fake_runtime(monkeypatch, created)

    target = ClassificationTarget("completeness", ("A", "B", "C"))
    dataset = _make_six_sample_dataset()
    sink = IdempotentSink()
    evaluator = DatasetEvaluator((target,), prediction_sink=sink, batch_size=2)

    good = [
        PredictionInput("r1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("r2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("r3", None, PredictionStatus.INVALID_OUTPUT),
        PredictionInput("r4", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("r5", dspy.Prediction(label="C"), PredictionStatus.VALID),
        PredictionInput("r6", dspy.Prediction(label="B"), PredictionStatus.VALID),
    ]

    broken_cases = [
        good[1:],  # missing r1
        good + [good[0]],  # duplicate r1
        [PredictionInput("r3", None, "NOT_RUN")] + [g for g in good if g.sample_id != "r3"],  # type: ignore[arg-type]
        [PredictionInput("unknown", dspy.Prediction(label="A"), PredictionStatus.VALID)] + good[1:],
        [PredictionInput("r1", None, PredictionStatus.VALID)] + good[1:],  # VALID with None
        [PredictionInput("r3", dspy.Prediction(label="Z"), PredictionStatus.INVALID_LABEL)]
        + [g for g in good if g.sample_id != "r3"],  # unnormalized raw label
    ]

    for broken in broken_cases:
        with pytest.raises(WrappedFailure):
            evaluator.evaluate_predictions(dataset=dataset, predictions=broken)
        assert sink.batches == {}


def test_program_evaluation_roundtrip_to_replay_and_engine_internal_evaluate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[FakeExecutionContext] = []
    _install_fake_runtime(monkeypatch, created)

    target = ClassificationTarget("completeness", ("A", "B", "C"))
    policy = EvaluationPolicy(
        scorers={target.name: MatrixScorer(REVIEW_MATRIX)},
        objectives=(Precision(target, "A"), Recall(target, "A"), Accuracy(target)),
        additional_metrics=(MacroF1(target),),
    )
    dataset = _make_six_sample_dataset()

    answers = {
        "review-r1": dspy.Prediction(label="A", rationale="self-contained"),
        "review-r2": dspy.Prediction(label="B"),
        "review-r3": dspy.Prediction(label=None, output_status="FORMAT_ERROR"),
        "review-r4": dspy.Prediction(label="A"),
        "review-r5": dspy.Prediction(label="C"),
        "review-r6": dspy.Prediction(label="B"),
    }

    class StubProgram(dspy.Module):
        def forward(self, review: str) -> dspy.Prediction:
            return answers[review]

    evaluator = DatasetEvaluator(
        targets=(target,),
        evaluation=policy,
        task_lm="lm-obj",
        task_adapter="adapter-obj",
        event_handler="handler-obj",
    )
    prog_report = evaluator.evaluate(
        program=StubProgram(),
        dataset=dataset,
        candidate_ref=("search-1", "0"),
        control="ctrl-obj",
    )

    assert len(created) == 1
    assert created[0].task_lm == "lm-obj"
    assert created[0].task_adapter == "adapter-obj"
    assert created[0].control == "ctrl-obj"
    assert created[0].event_handler == "handler-obj"
    assert created[0].finished is True
    assert prog_report.prediction_source == "program"
    assert prog_report.runtime_statistics.task_requests == 6
    assert prog_report.records is not None

    replay_inputs = [
        prediction_input_from_record(rec, (target,))
        for rec in prog_report.records
    ]
    replay_report = evaluator.evaluate_predictions(
        dataset=dataset,
        predictions=replay_inputs,
        candidate_ref=("search-1", "0"),
    )
    assert replay_report.prediction_source == "replay"
    assert replay_report.run_id != prog_report.run_id
    assert replay_report.runtime_statistics.task_requests == 0
    assert replay_report.mean_score == prog_report.mean_score
    assert replay_report.targets == prog_report.targets
    assert replay_report.records is not None
    assert [
        (r.sample_id, r.status, r.score, dict(r.predicted), r.rationale)
        for r in replay_report.records
    ] == [
        (r.sample_id, r.status, r.score, dict(r.predicted), r.rationale)
        for r in prog_report.records
    ]

    # Internal _evaluate must NOT call context.finish() or context.fail()
    engine_ctx = FakeExecutionContext(run_id="engine-run-7")
    r0 = evaluator._evaluate(
        dataset, program=StubProgram(), candidate_ref=("engine-run-7", "0"), context=engine_ctx
    )
    r1 = evaluator._evaluate(
        dataset, program=StubProgram(), candidate_ref=("engine-run-7", "1"), context=engine_ctx
    )
    assert engine_ctx.finished is False
    assert engine_ctx.failed_with == []
    assert r0.run_id == "engine-run-7" and r0.candidate_id == "0"
    assert r1.run_id == "engine-run-7" and r1.candidate_id == "1"


def test_concurrent_bounded_batch_evaluation_preserves_order_and_uses_threads() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    examples = tuple(
        dspy.Example(sample_id=f"s{i}", review=str(i), label="A").with_inputs("review")
        for i in range(6)
    )
    dataset = EvaluationDataset(examples=examples, split="test", version="v1")

    # Batch 0 has 4 items -> barrier(4) proves all 4 threads actually execute concurrently!
    batch0_barrier = threading.Barrier(4, timeout=5.0)
    thread_ids: set[int] = set()
    lock = threading.Lock()

    def predict_fn(_program: Any, row: dspy.Example) -> dspy.Prediction:
        idx = int(row["review"])
        with lock:
            thread_ids.add(threading.get_ident())
        if idx < 4:
            batch0_barrier.wait()
        return dspy.Prediction(label="A" if idx % 2 == 0 else "B")

    sink = IdempotentSink(lose_ack_once=True)
    evaluator = DatasetEvaluator(
        targets=(target,),
        runtime=RuntimeConfig(num_threads=1, evaluation_num_threads=4),
        prediction_sink=sink,
        batch_size=4,
    )
    ctx = FakeExecutionContext(run_id="conc-run", predict_fn=predict_fn)
    report = evaluator._evaluate(dataset, program=lambda **kw: kw, context=ctx)

    assert len(thread_ids) >= 2
    assert report.records is None
    assert report.total_count == 6
    assert math.isclose(report.exact_match_accuracy, 3 / 6)
    # 2 batches (size 4 and size 2), with 1 lost-ack retry inside sink.write -> 3 write attempts, 6 rows, 6 predict calls!
    assert len(sink.batches) == 2
    assert len(sink.rows) == 6
    assert sink.write_attempts == 3
    assert len(ctx.predict_calls) == 6

    stored = sink.ordered_records("conc-run", "0")
    assert tuple(r.sample_id for r in stored) == ("s0", "s1", "s2", "s3", "s4", "s5")
    assert sink.batches[("conc-run", "0", 0)].batch_index == 0
    assert sink.batches[("conc-run", "0", 1)].batch_index == 1

    # Compare in-memory vs sink-backed report
    mem_eval = DatasetEvaluator(targets=(target,))
    mem_ctx = FakeExecutionContext(
        run_id="mem-run",
        predict_fn=lambda _p, row: dspy.Prediction(label="A"),
    )
    base_report = mem_eval._evaluate(dataset, program=lambda **kw: kw, context=mem_ctx)
    cmp = compare_reports(
        base_report,
        report,
        dataset=dataset,
        candidate_records=stored,
    )
    assert (cmp.both_correct, cmp.fixed, cmp.regressed, cmp.both_wrong) == (3, 0, 3, 0)


def test_sink_failure_and_cancellation_prevent_completed_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = ClassificationTarget("completeness", ("A", "B"))
    examples = tuple(
        dspy.Example(sample_id=f"s{i}", review=str(i), label="A").with_inputs("review")
        for i in range(4)
    )
    dataset = EvaluationDataset(examples=examples, split="test", version="v1")

    # Sink failure on batch 1 after batch 0 succeeded
    created: list[FakeExecutionContext] = []
    _install_fake_runtime(
        monkeypatch, created, predict_fn=lambda _p, _r: dspy.Prediction(label="A")
    )
    failing_sink = IdempotentSink(fail_on_batch=1)
    evaluator = DatasetEvaluator(targets=(target,), prediction_sink=failing_sink, batch_size=2)
    with pytest.raises(WrappedFailure, match="sink failure on batch 1"):
        evaluator.evaluate(program=lambda **kw: kw, dataset=dataset)
    assert created[0].finished is False
    assert len(created[0].failed_with) == 1
    assert isinstance(created[0].failed_with[0], OSError)

    # Pre-cancelled before start -> zero predict calls, zero sink writes
    created_cancel: list[FakeExecutionContext] = []
    _install_fake_runtime(
        monkeypatch,
        created_cancel,
        predict_fn=lambda _p, _r: dspy.Prediction(label="A"),
        cancel_after_checks=1,
    )
    clean_sink = IdempotentSink()
    cancel_eval = DatasetEvaluator(targets=(target,), prediction_sink=clean_sink, batch_size=2)
    with pytest.raises(CancelledError):
        cancel_eval.evaluate(program=lambda **kw: kw, dataset=dataset)
    assert created_cancel[0].predict_calls == []
    assert clean_sink.batches == {}
    assert created_cancel[0].finished is False

    # Cancelled between batch 0 and batch 1
    # Check calls: 1 (entry), 2 (before batch 0), 3..4 (eval_one s0, s1), 5 (after batch 0), 6 (before batch 1)
    created_mid: list[FakeExecutionContext] = []
    _install_fake_runtime(
        monkeypatch,
        created_mid,
        predict_fn=lambda _p, _r: dspy.Prediction(label="A"),
        cancel_after_checks=6,
    )
    mid_sink = IdempotentSink()
    mid_eval = DatasetEvaluator(targets=(target,), prediction_sink=mid_sink, batch_size=2)
    with pytest.raises(CancelledError):
        mid_eval.evaluate(program=lambda **kw: kw, dataset=dataset)
    assert created_mid[0].predict_calls == ["s0", "s1"]
    assert list(mid_sink.batches.keys()) == [("run-1", "0", 0)]
    assert created_mid[0].finished is False


def test_dataset_validation_rejects_missing_ids_duplicates_group_by_and_label_leak() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))
    evaluator = DatasetEvaluator((target,))
    ctx = FakeExecutionContext()

    with pytest.raises(ValueError, match="nonempty"):
        evaluator._evaluate(
            EvaluationDataset(examples=(), split="test"),
            predictions=(),
            context=ctx,
        )

    with pytest.raises(ValueError, match="sample_id"):
        evaluator._evaluate(
            EvaluationDataset(examples=(dspy.Example(label="A"),), split="test"),
            predictions=(),
            context=ctx,
        )

    with pytest.raises(ValueError, match="duplicate sample_id"):
        evaluator._evaluate(
            EvaluationDataset(
                examples=(
                    dspy.Example(sample_id="s1", label="A"),
                    dspy.Example(sample_id="s1", label="B"),
                ),
                split="test",
            ),
            predictions=(),
            context=ctx,
        )

    with pytest.raises(ValueError, match="group_by"):
        evaluator._evaluate(
            EvaluationDataset(
                examples=(dspy.Example(sample_id="s1", entity_ids={}, label="A"),),
                split="test",
                group_by=("collection_id",),
            ),
            predictions=(PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),),
            context=ctx,
        )

    with pytest.raises(ValueError, match="leaks gold field"):
        evaluator._evaluate(
            EvaluationDataset(
                examples=(
                    dspy.Example(sample_id="s1", review="hi", label="A").with_inputs("review", "label"),
                ),
                split="test",
            ),
            predictions=(PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),),
            context=ctx,
        )


def test_concurrent_worker_error_propagates_cleanly() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))
    examples = tuple(
        dspy.Example(sample_id=f"s{i}", review=str(i), label="A").with_inputs("review")
        for i in range(4)
    )
    dataset = EvaluationDataset(examples=examples, split="test", version="v1")

    def flaky_predict(_program: Any, row: dspy.Example) -> dspy.Prediction:
        if row["sample_id"] == "s2":
            raise RuntimeError("boom on s2")
        return dspy.Prediction(label="A")

    evaluator = DatasetEvaluator(
        targets=(target,),
        runtime=RuntimeConfig(num_threads=1, evaluation_num_threads=4),
    )
    ctx = FakeExecutionContext(predict_fn=flaky_predict)
    with pytest.raises(RuntimeError, match="boom on s2"):
        evaluator._evaluate(dataset, program=lambda **kw: kw, context=ctx)


def test_dataset_evaluator_constructor_and_custom_metric_validation() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))

    with pytest.raises(ValueError, match="batch_size"):
        DatasetEvaluator((target,), batch_size=0)

    with pytest.raises(ValueError, match="batch_size"):
        DatasetEvaluator((target,), batch_size=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="PredictionSink"):
        DatasetEvaluator((target,), prediction_sink=object())  # type: ignore[arg-type]

    class BadMetric:
        def __init__(self, value: object) -> None:
            self._value = value

        @property
        def name(self) -> str:
            return "bad_metric"

        def compute(self, statistics: Any) -> object:
            return self._value

    ds = EvaluationDataset(examples=(dspy.Example(sample_id="s1", label="A"),), split="test")
    preds = (PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),)
    ctx = FakeExecutionContext()

    for bad_val in (float("nan"), float("inf"), True, "0.5"):
        ev = DatasetEvaluator((target,), EvaluationPolicy(additional_metrics=(BadMetric(bad_val),)))
        with pytest.raises((ValueError, TypeError), match="bad_metric"):
            ev._evaluate(ds, predictions=preds, context=ctx)

    ev_ok = DatasetEvaluator((target,))
    with pytest.raises(ValueError, match="candidate_ref"):
        ev_ok._evaluate(ds, predictions=preds, candidate_ref=("", "0"), context=ctx)
    with pytest.raises(ValueError, match="exactly one"):
        ev_ok._evaluate(ds, program=lambda **kw: kw, predictions=preds, context=ctx)


def test_standalone_real_module_uses_classification_adapter_and_propagates_confidence() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    spec = ClassificationProgramSpec(
        instructions="Classify completeness.",
        inputs=(InputSpec("review", str),),
        target=target,
        enable_confidence_output=True,
    )
    program = ClassificationProgramBuilder.build(spec)
    dataset = EvaluationDataset(
        examples=(
            dspy.Example(sample_id="s1", review="good", label="A").with_inputs("review"),
            dspy.Example(sample_id="s2", review="bad", label="B").with_inputs("review"),
            dspy.Example(sample_id="s3", review="broken", label="C").with_inputs("review"),
        ),
        split="test",
        version="real-v1",
    )
    class RawTextEngine:
        def __init__(self, texts: list[str]) -> None:
            self._iter = iter(texts)

        def complete(self, request: Any) -> Response:
            del request
            text = next(self._iter)
            return Response(
                id="resp-1",
                model="raw-test",
                message=Message(role="assistant", parts=(TextPart(text=text),)),
                finish_reason="stop",
                usage=Usage(input_tokens=1, output_tokens=1),
            )

    lm = BaseLM(
        model="raw-test",
        engine=RawTextEngine([
            '{"label": "A", "confidence": 0.42}',
            '{"label": "Z", "confidence": 0.9}',
            "not json at all",
        ]),
    )
    sink = IdempotentSink()
    evaluator = DatasetEvaluator(
        targets=(target,),
        task_lm=lm,
        prediction_sink=sink,
        batch_size=2,
        profile_id="review-v1",
    )
    report = evaluator.evaluate(program=program, dataset=dataset)

    assert report.records is None
    assert report.records_digest is not None
    stored = sink.ordered_records(report.run_id, "0")
    assert report.records_digest == records_digest(stored)
    assert [r.status for r in stored] == [
        PredictionStatus.VALID,
        PredictionStatus.INVALID_LABEL,
        PredictionStatus.FORMAT_ERROR,
    ]
    assert stored[0].signals is not None
    sig = stored[0].signals["completeness"]
    assert sig.profile_id == "review-v1"
    assert sig.confidence == 0.42
    assert sig.probabilities is None


def test_standalone_evaluate_defaults_to_classification_adapter_and_rejects_bound_lm_and_bad_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    spec = ClassificationProgramSpec(
        instructions="Classify completeness.",
        inputs=(InputSpec("review", str),),
        target=target,
    )
    dataset = EvaluationDataset(
        examples=(dspy.Example(sample_id="s1", review="text", label="A").with_inputs("review"),),
        split="test",
        version="v1",
    )

    # Verify ClassificationJSONAdapter.for_program attached when task_adapter is None
    created: list[FakeExecutionContext] = []
    _install_fake_runtime(
        monkeypatch, created, predict_fn=lambda _p, _r: dspy.Prediction(label="A")
    )
    clean_program = ClassificationProgramBuilder.build(spec)
    DatasetEvaluator((target,), task_lm=DummyLM([])).evaluate(program=clean_program, dataset=dataset)
    assert isinstance(created[0].task_adapter, ClassificationJSONAdapter)

    # Reject explicitly LM-bound predictor BEFORE any model call
    bound_program = ClassificationProgramBuilder.build(spec)
    bound_program.lm = DummyLM([{"label": "A"}])
    with pytest.raises(WrappedFailure, match="explicitly bound LM"):
        DatasetEvaluator((target,), task_lm=DummyLM([])).evaluate(
            program=bound_program, dataset=dataset
        )
    assert created[-1].predict_calls == []

    # Reject missing/bad program inputs BEFORE any model call (real ExecutionContext)
    monkeypatch.undo()
    calls = 0

    class CountingLM(DummyLM):
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return super().__call__(*args, **kwargs)

    bad_inputs_ds = EvaluationDataset(
        examples=(dspy.Example(sample_id="s1", wrong_field="x", label="A").with_inputs("wrong_field"),),
        split="test",
        version="v1",
    )
    with pytest.raises(ExecutionFailed):
        DatasetEvaluator((target,), task_lm=CountingLM([])).evaluate(
            program=clean_program, dataset=bad_inputs_ds
        )
    assert calls == 0

    no_inputs_ds = EvaluationDataset(
        examples=(dspy.Example(sample_id="s1", review="x", label="A"),),
        split="test",
        version="v1",
    )
    with pytest.raises(ExecutionFailed):
        DatasetEvaluator((target,), task_lm=CountingLM([])).evaluate(
            program=clean_program, dataset=no_inputs_ds
        )
    assert calls == 0


def test_verify_reused_validation_records_happy_path_and_objectives() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    examples = (
        dspy.Example(
            sample_id="v1", entity_ids={"collection_id": "c1"}, review="r1", label="A"
        ).with_inputs("review"),
        dspy.Example(
            sample_id="v2", entity_ids={"collection_id": "c2"}, review="r2", label="B"
        ).with_inputs("review"),
        dspy.Example(
            sample_id="v3", entity_ids={"collection_id": "c3"}, review="r3", label="C"
        ).with_inputs("review"),
    )
    dataset = EvaluationDataset(
        examples=examples,
        split="validation",
        version="val-v1",
        group_by=("collection_id",),
    )
    policy = EvaluationPolicy(
        scorers={target.name: MatrixScorer(REVIEW_MATRIX)},
        objectives=(Precision(target, "A"), Recall(target, "B")),
    )
    ev = DatasetEvaluator(targets=(target,), evaluation=policy)
    report = ev.evaluate_predictions(
        dataset=dataset,
        predictions=(
            PredictionInput("v1", dspy.Prediction(label="A"), PredictionStatus.VALID),
            PredictionInput("v2", dspy.Prediction(label="C"), PredictionStatus.VALID),
            PredictionInput("v3", None, PredictionStatus.FORMAT_ERROR),
        ),
        candidate_ref=("search-1", "0"),
    )
    assert report.records is not None
    shuffled = (report.records[2], report.records[0], report.records[1])

    verified = verify_reused_validation_records(
        dataset,
        (target,),
        policy,
        shuffled,
        expected_digest=report.records_digest,
    )
    assert tuple(r.sample_id for r in verified) == ("v1", "v2", "v3")
    assert verified[1].score == 0.5
    assert verified[2].status == PredictionStatus.FORMAT_ERROR
    assert verified[2].score == 0.0

    # Also works when expected_digest is omitted.
    verified_no_digest = verify_reused_validation_records(dataset, (target,), policy, shuffled)
    assert verified_no_digest == verified


def test_verify_reused_validation_records_rejections() -> None:
    from dataclasses import replace

    target = ClassificationTarget("completeness", ("A", "B", "C"))
    examples = (
        dspy.Example(
            sample_id="v1", entity_ids={"collection_id": "c1"}, review="r1", label="A"
        ).with_inputs("review"),
        dspy.Example(
            sample_id="v2", entity_ids={"collection_id": "c2"}, review="r2", label="B"
        ).with_inputs("review"),
    )
    dataset = EvaluationDataset(
        examples=examples,
        split="validation",
        version="val-v1",
        group_by=("collection_id",),
    )
    exact_policy = EvaluationPolicy()
    matrix_policy = EvaluationPolicy(scorers={target.name: MatrixScorer(REVIEW_MATRIX)})

    report = DatasetEvaluator(targets=(target,), evaluation=exact_policy).evaluate_predictions(
        dataset=dataset,
        predictions=(
            PredictionInput("v1", dspy.Prediction(label="A"), PredictionStatus.VALID),
            PredictionInput("v2", dspy.Prediction(label="C"), PredictionStatus.VALID),
        ),
    )
    assert report.records is not None
    rec1, rec2 = report.records
    good = (rec1, rec2)

    # Non-validation split rejected (INV-001).
    for bad_split in ("test", "train", "development"):
        with pytest.raises(ValueError, match="split='validation'"):
            verify_reused_validation_records(
                replace(dataset, split=bad_split), (target,), exact_policy, good
            )

    # Digest mismatch rejected.
    with pytest.raises(ValueError, match="records_digest mismatch"):
        verify_reused_validation_records(
            dataset, (target,), exact_policy, good, expected_digest="0" * 64
        )

    # Missing / duplicate / extra sample_id rejected.
    with pytest.raises(ValueError, match="coverage mismatch"):
        verify_reused_validation_records(dataset, (target,), exact_policy, (rec1,))
    with pytest.raises(ValueError, match="duplicate sample_id"):
        verify_reused_validation_records(dataset, (target,), exact_policy, (rec1, rec1))
    extra = replace(rec1, sample_id="v3")
    with pytest.raises(ValueError, match="coverage mismatch"):
        verify_reused_validation_records(dataset, (target,), exact_policy, (rec1, rec2, extra))

    # entity_ids mismatch rejected.
    with pytest.raises(ValueError, match="entity_ids mismatch"):
        verify_reused_validation_records(
            dataset,
            (target,),
            exact_policy,
            (replace(rec1, entity_ids={"collection_id": "other"}), rec2),
        )

    # Gold label mismatch rejected.
    with pytest.raises(ValueError, match="gold label mismatch"):
        verify_reused_validation_records(
            dataset,
            (target,),
            exact_policy,
            (replace(rec1, gold={"completeness": "C"}), rec2),
        )

    # Status / predicted / target_scores / score drift rejected (INV-008).
    with pytest.raises(ValueError, match="status"):
        verify_reused_validation_records(
            dataset,
            (target,),
            exact_policy,
            (replace(rec1, status=PredictionStatus.FORMAT_ERROR), rec2),
        )
    with pytest.raises(ValueError, match="score mismatch|target_scores mismatch"):
        verify_reused_validation_records(
            dataset,
            (target,),
            exact_policy,
            (replace(rec1, score=0.25), rec2),
        )
    with pytest.raises(ValueError, match="target_scores mismatch"):
        verify_reused_validation_records(
            dataset,
            (target,),
            exact_policy,
            (replace(rec1, target_scores={"completeness": 0.5}), rec2),
        )
    with pytest.raises(ValueError, match="target_scores mismatch"):
        # Exact-match records fail verification under MatrixScorer (v2: B->C scores 0.5).
        verify_reused_validation_records(dataset, (target,), matrix_policy, good)

    # Gold leak in dataset inputs rejected (INV-002).
    leaked_ds = EvaluationDataset(
        examples=(
            dspy.Example(
                sample_id="v1", entity_ids={"collection_id": "c1"}, review="r1", label="A"
            ).with_inputs("review", "label"),
            examples[1],
        ),
        split="validation",
        version="val-v1",
        group_by=("collection_id",),
    )
    with pytest.raises(ValueError, match="leaks gold field"):
        verify_reused_validation_records(leaked_ds, (target,), exact_policy, good)


@pytest.mark.parametrize("text", ['{"label":"1"', '[{"label":"1"}]', '{"label":"1"} trailing'])
def test_malformed_completion_never_repairs_a_valid_label(text: str) -> None:
    target = ClassificationTarget("kind", ("1", "invalid"))
    program = ClassificationProgramBuilder.build(ClassificationProgramSpec(
        instructions="Classify text.", inputs=(InputSpec("review"),), target=target,
    ))
    adapter = ClassificationJSONAdapter.for_program(program, (target,))
    parsed = adapter.parse(program.signature, text)
    assert parsed["output_status"] == PredictionStatus.FORMAT_ERROR.value
    assert parsed["label"] is None


def test_dataset_evaluator_executes_via_model_gateway_and_profile() -> None:
    import json

    from dspy._vendor.lm15.transports import TransportResponse

    class _ScriptedTransport:
        def __init__(self, labels: list[str]) -> None:
            self._labels = iter(labels)
            self.requests: list[Any] = []

        def stream(self, request: Any) -> TransportResponse:
            self.requests.append(request)
            label = next(self._labels)
            payload = {
                "id": f"chatcmpl-{len(self.requests)}",
                "object": "chat.completion",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"label": label, "confidence": 0.8}),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            body = json.dumps(payload).encode("utf-8")
            return TransportResponse(
                status=200,
                reason="OK",
                headers=[("x-request-id", f"req-{len(self.requests)}"), ("content-type", "application/json")],
                http_version="HTTP/1.1",
                chunks=iter((body,)),
                release=lambda _done: None,
            )

    transport = _ScriptedTransport(["A", "C"])
    exchanges: list[ModelCallExchange] = []
    gateway = ModelGateway(
        GatewayConfig(
            endpoints={
                "openai-gw": EndpointConfig(
                    protocol="openai-chat",
                    base_url="https://openai-gateway.example/api/v3",
                    api_key="sk-test-secret",
                    path_mode="direct",
                    auth_header="bearer",
                    max_retries=1,
                )
            },
            transport=transport,
        )
    )
    profile = ModelProfile(
        profile_id="eval-profile-v1",
        endpoint_id="openai-gw",
        model="gpt-4o-mini",
        temperature=0.0,
    )
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    spec = ClassificationProgramSpec(
        instructions="Classify completeness.",
        inputs=(InputSpec("review", str),),
        target=target,
        enable_confidence_output=True,
    )
    program = ClassificationProgramBuilder.build(spec)
    dataset = EvaluationDataset(
        examples=(
            dspy.Example(sample_id="s1", review="good", label="A").with_inputs("review"),
            dspy.Example(sample_id="s2", review="bad", label="B").with_inputs("review"),
        ),
        split="validation",
        version="gw-v1",
    )

    with pytest.raises(ValueError, match="either task_lm or model_profile"):
        DatasetEvaluator(
            targets=(target,),
            task_lm=DummyLM([]),
            gateway=gateway,
            model_profile=profile,
        )
    with pytest.raises(ValueError, match="gateway is required"):
        DatasetEvaluator(targets=(target,), model_profile=profile)

    evaluator = DatasetEvaluator(
        targets=(target,),
        gateway=gateway,
        model_profile=profile,
        trace_sink=exchanges.append,
    )
    report = evaluator.evaluate(program=program, dataset=dataset)
    assert report.prediction_source == "program"
    assert report.total_count == 2
    assert report.valid_count == 2
    assert math.isclose(report.mean_score, 0.5)
    assert report.records is not None
    assert report.records[0].signals is not None
    assert report.records[0].signals["completeness"].profile_id == "eval-profile-v1"
    assert report.runtime_statistics.task_requests == 2
    assert len(transport.requests) == 2
    assert len(exchanges) == 2
    for ex in exchanges:
        header_keys = {k.lower() for k in ex.request_headers}
        assert "authorization" not in header_keys

    # Replay must not touch the gateway.
    replay_report = evaluator.evaluate_predictions(
        dataset=dataset,
        predictions=(
            PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),
            PredictionInput("s2", dspy.Prediction(label="C"), PredictionStatus.VALID),
        ),
    )
    assert replay_report.prediction_source == "replay"
    assert len(transport.requests) == 2

    # Per-call gateway + model_profile override on a bare DatasetEvaluator works too.
    override_transport = _ScriptedTransport(["A", "B"])
    override_gateway = ModelGateway(
        GatewayConfig(
            endpoints={
                "openai-gw": EndpointConfig(
                    protocol="openai-chat",
                    base_url="https://openai-gateway.example/api/v3",
                    api_key="sk-override-secret",
                    path_mode="direct",
                    auth_header="bearer",
                )
            },
            transport=override_transport,
        )
    )
    bare_report = DatasetEvaluator(targets=(target,)).evaluate(
        program=program,
        dataset=dataset,
        gateway=override_gateway,
        model_profile=profile,
    )
    assert bare_report.mean_score == 1.0
    assert len(override_transport.requests) == 2
