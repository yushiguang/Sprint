"""Contract tests for official dspy.GEPA search integration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import dspy
import pytest
from dspy.utils import DummyLM
from dspy.utils.exceptions import AdapterParseError

from sprint.engine._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
    RuntimeConfig,
)
from sprint.engine._integrations.callbacks import SearchSnapshot
from sprint.engine._integrations.gepa import GEPARunner, search
from sprint.engine._integrations.reflection import ReflectionConfig
from sprint.engine.results import (
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
    SearchResult,
)


class _InvalidMarker(NamedTuple):
    status: str


class _NormalizingTaskAdapter(dspy.JSONAdapter):
    """Minimal classification TaskAdapter normalizing invalid/missing labels before trace capture."""

    def __init__(self, allowed_labels: tuple[str, ...]) -> None:
        super().__init__()
        self._allowed = set(allowed_labels)

    def parse(self, signature, completion):
        if set(signature.output_fields.keys()) != {"label"}:
            return super().parse(signature, completion)
        try:
            fields = super().parse(signature, completion)
        except AdapterParseError as error:
            fields = error.parsed_result
        if not isinstance(fields, dict):
            status = PredictionStatus.FORMAT_ERROR.value
        elif fields.get("label") is None:
            status = PredictionStatus.MISSING_LABEL.value
        elif fields["label"] not in self._allowed:
            status = PredictionStatus.INVALID_LABEL.value
        else:
            return fields
        return {"label": _InvalidMarker(status)}

    def __call__(self, lm, lm_kwargs, signature, demos, inputs):
        rows = super().__call__(lm, lm_kwargs, signature, demos, inputs)
        if set(signature.output_fields.keys()) == {"label"}:
            for row in rows:
                val = row["label"]
                if isinstance(val, _InvalidMarker):
                    row.update(label=None, output_status=val.status)
                else:
                    row["output_status"] = PredictionStatus.VALID.value
        return rows


# ---------------------------------------------------------------------------
# Offline test doubles (DummyLM only, zero network calls)
# ---------------------------------------------------------------------------


class RecordingDummyLM(DummyLM):
    """DummyLM that records every message list even when dspy disable_history=True."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        super().__init__(responses)
        self.recorded_messages: list[Any] = []
        orig_complete = self._engine_spec._complete_messages

        def _wrapped_complete(messages):
            self.recorded_messages.append(messages)
            return orig_complete(messages)

        self._engine_spec._complete_messages = _wrapped_complete


class CancelledError(RuntimeError):
    """Synthetic cancellation exception raised by FakeContext.check()."""


@dataclass
class FakeControl:
    stop_requested: bool = False
    cancelled: bool = False


@dataclass
class FakeContext:
    run_id: str
    task_lm: Any
    reflection_lm: Any
    task_adapter: dspy.Adapter | None = None
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    control: FakeControl = field(default_factory=FakeControl)
    sample_evaluator: Any = None
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    fail_emit: bool = False
    on_emit_hook: Any = None

    def check(self) -> None:
        if self.control.cancelled:
            raise CancelledError("run cancelled")

    def statistics(self) -> RuntimeStatistics:
        task_calls = len(getattr(self.task_lm, "recorded_messages", ()))
        refl_calls = len(getattr(self.reflection_lm, "recorded_messages", ()))
        return RuntimeStatistics(task_requests=task_calls, reflection_requests=refl_calls)

    def emit(self, stage: str, **details: Any) -> None:
        if self.on_emit_hook is not None:
            self.on_emit_hook(stage, details)
        if self.fail_emit:
            raise RuntimeError("event sink down")
        self.events.append((stage, details))


@dataclass(frozen=True)
class FakeRecallObjective:
    name: str
    target: str
    label: str
    kind: str = "recall"


@dataclass(frozen=True)
class FakePrecisionObjective:
    name: str
    target: str
    label: str
    kind: str = "precision"


@dataclass(frozen=True)
class FakeValidObjective:
    name: str = "valid"
    kind: str = "valid"


class FakeSampleEvaluator:
    """Contract-compatible SampleEvaluator for offline GEPA search tests."""

    def __init__(
        self,
        targets: tuple[ClassificationTarget, ...],
        evaluation: EvaluationPolicy,
        *,
        fail_on_sample_id: str | None = None,
    ) -> None:
        self.targets = targets
        self.evaluation = evaluation
        self.fail_on_sample_id = fail_on_sample_id

    def evaluate(
        self,
        gold: dspy.Example,
        pred: dspy.Prediction | None,
        *,
        status: PredictionStatus | None = None,
        candidate_id: str = "0",
        signals: Any = None,
    ) -> PredictionRecord:
        sample_id = str(getattr(gold, "sample_id", "unknown"))
        if self.fail_on_sample_id is not None and sample_id == self.fail_on_sample_id:
            raise ValueError(f"scorer bug on {sample_id}")

        gold_map = {t.name: str(getattr(gold, t.gold_field)) for t in self.targets}

        raw_status = status
        if raw_status is None and pred is not None:
            st = pred.get("output_status") if hasattr(pred, "get") else getattr(pred, "output_status", None)
            if st is not None:
                raw_status = PredictionStatus(st) if isinstance(st, str) else st

        predicted_map: dict[str, str | None] = {}
        derived_status = PredictionStatus.VALID
        if raw_status is not None and raw_status != PredictionStatus.VALID:
            derived_status = raw_status
            for t in self.targets:
                predicted_map[t.name] = None
        else:
            for t in self.targets:
                val = (
                    pred.get(t.prediction_field)
                    if pred is not None and hasattr(pred, "get")
                    else getattr(pred, t.prediction_field, None)
                )
                if val is None:
                    derived_status = PredictionStatus.MISSING_LABEL
                    predicted_map[t.name] = None
                elif val not in t.labels:
                    derived_status = PredictionStatus.INVALID_LABEL
                    predicted_map[t.name] = None
                else:
                    predicted_map[t.name] = str(val)

        if derived_status != PredictionStatus.VALID:
            target_scores = {t.name: 0.0 for t in self.targets}
            overall = 0.0
        else:
            target_scores = {
                t.name: float(gold_map[t.name] == predicted_map[t.name]) for t in self.targets
            }
            overall = sum(target_scores.values()) / len(self.targets)

        return PredictionRecord(
            candidate_id=candidate_id,
            sample_id=sample_id,
            entity_ids={},
            gold=gold_map,
            predicted=predicted_map,
            status=derived_status,
            score=overall,
            target_scores=target_scores,
        )

    def objectives(self, record: PredictionRecord) -> dict[str, float]:
        out: dict[str, float] = {}
        valid = record.status == PredictionStatus.VALID
        for obj in self.evaluation.objectives:
            kind = getattr(obj, "kind", "")
            if kind == "valid":
                out[obj.name] = float(valid)
            elif kind == "precision":
                if valid and record.predicted.get(obj.target) == obj.label:
                    out[obj.name] = float(record.gold.get(obj.target) == obj.label)
            elif kind == "recall" and record.gold.get(obj.target) == obj.label:
                out[obj.name] = float(valid and record.predicted.get(obj.target) == obj.label)
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_example(sample_id: str, review: str, label: str, synopsis: str = "", **extra: Any) -> dspy.Example:
    return dspy.Example(
        sample_id=sample_id,
        review=review,
        synopsis=synopsis,
        label=label,
        **extra,
    ).with_inputs("review", "synopsis")


def _single_target(labels: tuple[str, ...] = ("A", "B", "C")) -> tuple[ClassificationTarget, ...]:
    return (ClassificationTarget(name="completeness", labels=labels),)


class _SinglePredictModule(dspy.Module):
    def __init__(self, instructions: str = "Classify review completeness.") -> None:
        super().__init__()
        sig = dspy.Signature("review, synopsis -> label", instructions=instructions)
        self.classify = dspy.Predict(sig)

    def forward(self, review: str, synopsis: str = "") -> dspy.Prediction:
        return self.classify(review=review, synopsis=synopsis)


class _StrictLiteralModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()

        class _Sig(dspy.Signature):
            """Classify review completeness."""

            review: str = dspy.InputField()
            synopsis: str = dspy.InputField()
            label: Literal["A", "B"] = dspy.OutputField()

        self.classify = dspy.Predict(_Sig)

    def forward(self, review: str, synopsis: str = "") -> dspy.Prediction:
        return self.classify(review=review, synopsis=synopsis)


class _TwoStepModule(dspy.Module):
    """Two-predictor program for multi-component and merge tests."""

    def __init__(self) -> None:
        super().__init__()
        self.step1 = dspy.Predict(
            dspy.Signature("review, synopsis -> cue", instructions="Step 1: extract cue.")
        )
        self.step2 = dspy.Predict(
            dspy.Signature("review, synopsis, cue -> label", instructions="Step 2: choose label.")
        )

    def forward(self, review: str, synopsis: str = "") -> dspy.Prediction:
        first = self.step1(review=review, synopsis=synopsis)
        return self.step2(review=review, synopsis=synopsis, cue=first.cue)


# ---------------------------------------------------------------------------
# 1. Core search lifecycle, lineage, isolation, and iteration branches
# ---------------------------------------------------------------------------


def test_search_basic_accepted_lineage_and_test_isolation() -> None:
    targets = _single_target()
    train = [_make_example("tr-1", "还是前一本好。", "C", metadata={"secret": "PRIVATE_META"})]
    val = [_make_example("val-1", "《山路》的插图好。", "A", metadata={"secret": "PRIVATE_META"})]
    test = [_make_example("te-1", "TEST_SENTINEL_1", "B")]

    # Seed val (A=1.0), parent train (A=0.0), child train (C=1.0), child val (A=1.0)
    task_lm = RecordingDummyLM([{"label": p} for p in ("A", "A", "C", "A")])
    refl_lm = RecordingDummyLM([{"new_instruction": "先判断原文是否自足。"}])

    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val, test=test),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=4,
            reflection_minibatch_size=1,
            use_merge=False,
            seed=42,
        ),
    )
    ctx = FakeContext(
        run_id="run-basic-1",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        task_adapter=None,  # Must default to JSONAdapter
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )

    result = search(task, ctx)

    assert isinstance(result, SearchResult)
    assert result.run_id == "run-basic-1"
    assert result.baseline_id == "0"
    assert result.optimizer_best_id == "0"
    assert result.seed == 42
    assert len(result.candidates) == 2

    c0, c1 = result.candidates
    assert c0.candidate_id == "0"
    assert c0.parent_ids == ()
    assert c0.validation_score == 1.0
    assert c0.validation_sample_scores == {"val-1": 1.0}
    assert c0.discovery_metric_calls == 0

    assert c1.candidate_id == "1"
    assert c1.parent_ids == ("0",)
    assert c1.validation_score == 1.0
    assert c1.validation_sample_scores == {"val-1": 1.0}
    assert c1.discovery_metric_calls == 3

    assert c0.program is not None and c1.program is not None
    assert c0.program.classify.signature.instructions != c1.program.classify.signature.instructions
    assert "先判断原文是否自足" in c1.program.classify.signature.instructions

    # Iterations record exact train sample IDs and accepted candidate
    assert len(result.iterations) == 1
    it = result.iterations[0]
    assert it.iteration == 1
    assert it.branch == "REFLECTION"
    assert it.parent_ids == ("0",)
    assert it.minibatches == (("tr-1",),)
    assert it.outcome == "ACCEPTED"
    assert it.candidate_id == "1"

    # Statistics reflect budget, calls, and counts accurately
    stats = result.statistics
    assert stats.budget_limit == 4
    assert stats.metric_calls == 4
    assert stats.stop_reason == "BUDGET"
    assert stats.iterations == 1
    assert stats.candidates == 2
    assert stats.accepted_proposals == 1
    assert stats.rejected_proposals == 0
    assert stats.skipped_iterations == 0

    # Isolation: test set and private metadata never entered any LM call
    all_messages = [str(m) for m in task_lm.recorded_messages + refl_lm.recorded_messages]
    assert len(task_lm.recorded_messages) == 4
    assert len(refl_lm.recorded_messages) == 1
    assert all("TEST_SENTINEL_1" not in msg for msg in all_messages)
    assert all("PRIVATE_META" not in msg for msg in all_messages)

    # Public events must NOT expose train sample IDs or GEPAState
    stages = [s for s, _ in ctx.events]
    assert "candidate_validated" in stages
    assert "iteration_finished" in stages
    assert stages[-1] == "search_stopped"
    for stage, details in ctx.events:
        assert "tr-1" not in str(details), f"train sample_id leaked in public event {stage}"


@pytest.mark.parametrize(
    ("answers", "expected_outcome", "expected_candidates", "expected_refl_calls"),
    [
        (("A", "C"), "SKIPPED", 1, 0),          # Perfect parent minibatch -> SKIPPED
        (("A", "A", "A"), "REJECTED", 1, 1),    # Tied 0.0 -> 0.0 -> REJECTED (strict improvement)
        (("A", "A", "C", "A"), "ACCEPTED", 2, 1),  # Improved 0.0 -> 1.0 -> ACCEPTED
    ],
)
def test_search_three_iteration_branches(
    answers: tuple[str, ...],
    expected_outcome: str,
    expected_candidates: int,
    expected_refl_calls: int,
) -> None:
    targets = _single_target()
    train = [_make_example("tr-1", "那本更好。", "C")]
    val = [_make_example("val-1", "《山路》篇幅短。", "A")]

    task_lm = RecordingDummyLM([{"label": p} for p in answers])
    refl_lm = RecordingDummyLM([{"new_instruction": "先核对短评。"}])
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=len(answers),
            reflection_minibatch_size=1,
            use_merge=False,
            seed=0,
        ),
    )
    ctx = FakeContext(
        run_id=f"run-branch-{expected_outcome}",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )

    result = GEPARunner().run(task, ctx)

    assert len(result.candidates) == expected_candidates
    assert len(result.iterations) == 1
    assert result.iterations[0].outcome == expected_outcome
    assert result.iterations[0].branch == "REFLECTION"
    assert len(refl_lm.recorded_messages) == expected_refl_calls
    if expected_outcome == "ACCEPTED":
        assert result.iterations[0].candidate_id == "1"
        assert result.statistics.accepted_proposals == 1
    elif expected_outcome == "REJECTED":
        assert result.iterations[0].candidate_id is None
        assert result.statistics.rejected_proposals == 1
    else:
        assert result.iterations[0].candidate_id is None
        assert result.statistics.skipped_iterations == 1


def test_search_budget_stops_before_unfunded_child_minibatch() -> None:
    """Fresh seed and non-perfect parent fit, but the child does not."""
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "这本译得好。", "B")]
    val = [
        _make_example("val-1", "《山路》好读。", "A"),
        _make_example("val-2", "《新雪》很短。", "A"),
    ]
    task_lm = RecordingDummyLM([{"label": p} for p in "BAABBA"])
    refl_lm = RecordingDummyLM([{"new_instruction": "Check the review first."}])

    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=3,
            reflection_minibatch_size=1,
            use_merge=False,
            seed=0,
        ),
    )
    ctx = FakeContext(
        run_id="run-budget-stop",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )

    result = search(task, ctx)

    assert len(task_lm.recorded_messages) == 3
    assert not refl_lm.recorded_messages
    assert len(result.candidates) == 1
    assert result.statistics.budget_limit == 3
    assert result.statistics.metric_calls == 3
    assert result.statistics.stop_reason == "BUDGET"
    assert result.statistics.num_full_val_evals == 1
    assert result.statistics.budget_exhausted_iterations == 1
    assert result.statistics.skipped_iterations == 0
    assert result.iterations[-1].outcome == "BUDGET_EXHAUSTED"
    assert result.statistics.failed_iterations == result.statistics.unknown_iterations == 0
    assert result.candidates[0].discovery_metric_calls == 0
    assert result.candidates[0].validation_sample_scores == {"val-1": 0.0, "val-2": 1.0}
    assert [d["metric_calls"] for s, d in ctx.events if s == "budget_updated"] == [2, 3]


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("remaining", [1, 3, 5, 6])
def test_parallel_budget_never_splits_a_batch(reuse, remaining):
    from dspy.utils.callback import BaseCallback

    targets = _single_target()
    train = [_make_example(f"t{i}", f"train {i}", "C") for i in range(2)]
    val = [_make_example(f"v{i}", f"validation {i}", "B") for i in range(2)]
    records = _make_seed_records(targets, val, ["A", "A"]) if reuse else None
    seed_cost = 0 if reuse else 2
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=seed_cost + remaining, reflection_minibatch_size=2),
    )
    batches = []

    class Dispatch(BaseCallback):
        def on_evaluate_start(self, call_id, instance, inputs):
            batches.append(sorted(row.sample_id for row in instance.devset))

    ctx = FakeContext(
        run_id="whole-batches",
        task_lm=RecordingDummyLM([{"label": x} for x in ("A" * seed_cost + "AACCBB")]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Improved."}]),
        runtime=RuntimeConfig(num_threads=2, capture_search_predictions=True),
    )
    ctx.dspy_callbacks = [Dispatch()]
    result = search(task, ctx, precomputed_seed_validation=records)
    expected = [] if reuse else [["v0", "v1"]]
    expected += [["t0", "t1"], ["t0", "t1"], ["v0", "v1"]][:remaining // 2]
    assert batches == expected
    assert len(ctx.task_lm.recorded_messages) == result.statistics.metric_calls == 2 * len(expected)
    assert len(ctx.reflection_lm.recorded_messages) == int(remaining >= 4)
    assert result.statistics.stop_reason == "BUDGET"
    assert set(result.validation_records) == ({"0", "1"} if remaining == 6 else {"0"})
    assert result.statistics.num_full_val_evals == int(not reuse) + int(remaining == 6)


# ---------------------------------------------------------------------------
# 2. Stop requests, custom stop_condition, and cancellation
# ---------------------------------------------------------------------------


def test_search_stop_requested_after_seed_and_mid_iteration() -> None:
    targets = _single_target(("A", "C"))
    train = [_make_example("tr-1", "还是那本好。", "C")]
    val = [_make_example("val-1", "《渡口》译得好。", "A")]

    # Case 1: stop requested immediately on seed validation -> only seed returned
    ctx1 = FakeContext(
        run_id="run-stop-seed",
        task_lm=RecordingDummyLM([{"label": "A"}]),
        reflection_lm=RecordingDummyLM([]),
        sample_evaluator=FakeSampleEvaluator(targets, EvaluationPolicy()),
    )
    ctx1.on_emit_hook = lambda stage, d: (
        setattr(ctx1.control, "stop_requested", True)
        if stage == "candidate_validated" and d.get("candidate_id") == "0"
        else None
    )
    task1 = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=20, reflection_minibatch_size=1),
    )
    res1 = search(task1, ctx1)
    assert len(res1.candidates) == 1
    assert res1.iterations == ()
    assert res1.statistics.stop_reason == "REQUESTED"
    assert len(ctx1.task_lm.recorded_messages) == 1

    # Case 2: stop requested during iteration 1 -> finishes iteration 1, stops before iteration 2
    ctx2 = FakeContext(
        run_id="run-stop-iter1",
        task_lm=RecordingDummyLM([{"label": x} for x in "AACA"]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Check review text first."}]),
        sample_evaluator=FakeSampleEvaluator(targets, EvaluationPolicy()),
    )
    ctx2.on_emit_hook = lambda stage, d: (
        setattr(ctx2.control, "stop_requested", True)
        if stage == "budget_updated" and d["iteration"] == 1
        else None
    )
    res2 = search(task1, ctx2)
    assert len(res2.candidates) == 2
    assert len(res2.iterations) == 1
    assert res2.statistics.stop_reason == "REQUESTED"


def test_search_custom_stop_condition_snapshot_and_validation() -> None:
    targets = _single_target(("A", "C"))
    train = [_make_example("tr-1", "还是那本好。", "C")]
    val = [_make_example("val-1", "《渡口》译得好。", "A")]
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=20, reflection_minibatch_size=1),
    )

    seen_snapshots: list[SearchSnapshot] = []

    def stop_at_two_candidates(snapshot: SearchSnapshot) -> bool:
        seen_snapshots.append(snapshot)
        return snapshot.candidate_count >= 2

    ctx = FakeContext(
        run_id="run-stop-cond",
        task_lm=RecordingDummyLM([{"label": x} for x in "AACA"]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Focus on review."}]),
        sample_evaluator=FakeSampleEvaluator(targets, EvaluationPolicy()),
    )
    result = search(task, ctx, stop_condition=stop_at_two_candidates)

    assert len(result.candidates) == 2
    assert result.statistics.stop_reason == "CONDITION"
    assert len(seen_snapshots) == 2
    assert seen_snapshots[0].iteration == 0
    assert seen_snapshots[0].candidate_count == 1
    assert seen_snapshots[1].iteration == 1
    assert seen_snapshots[1].candidate_count == 2
    assert isinstance(seen_snapshots[1].usage, RuntimeStatistics)

    # Non-bool return from stop_condition must raise TypeError (POLICY failure)
    ctx_bad = FakeContext(
        run_id="run-bad-stop",
        task_lm=RecordingDummyLM([{"label": "A"}]),
        reflection_lm=RecordingDummyLM([]),
        sample_evaluator=FakeSampleEvaluator(targets, EvaluationPolicy()),
    )
    with pytest.raises(TypeError, match="must return bool"):
        search(task, ctx_bad, stop_condition=lambda snap: 1)  # type: ignore[arg-type, return-value]


def test_search_cancellation_before_and_during_compile() -> None:
    targets = _single_target(("A", "C"))
    train = [_make_example("tr-1", "还是那本好。", "C")]
    val = [_make_example("val-1", "《渡口》译得好。", "A")]
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=10, reflection_minibatch_size=1),
    )

    # Pre-cancelled: zero LM calls
    ctx0 = FakeContext(
        run_id="run-cancel-0",
        task_lm=RecordingDummyLM([{"label": "A"}]),
        reflection_lm=RecordingDummyLM([]),
        control=FakeControl(cancelled=True),
        sample_evaluator=FakeSampleEvaluator(targets, EvaluationPolicy()),
    )
    with pytest.raises(CancelledError):
        search(task, ctx0)
    assert len(ctx0.task_lm.recorded_messages) == 0

    # Cancelled right after seed validation: raises CancelledError instead of returning seed
    ctx1 = FakeContext(
        run_id="run-cancel-1",
        task_lm=RecordingDummyLM([{"label": "A"}]),
        reflection_lm=RecordingDummyLM([]),
        sample_evaluator=FakeSampleEvaluator(targets, EvaluationPolicy()),
    )
    ctx1.on_emit_hook = lambda stage, d: (
        setattr(ctx1.control, "cancelled", True)
        if stage == "candidate_validated"
        else None
    )
    with pytest.raises(CancelledError):
        search(task, ctx1)


# ---------------------------------------------------------------------------
# 3. Error guards: metric crash, program crash, proposal failure, failing emit
# ---------------------------------------------------------------------------


def test_search_guard_surfaces_swallowed_metric_exception() -> None:
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train", "A")]
    val = [_make_example("v1", "first", "A"), _make_example("v2", "second", "A")]

    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
    )
    ctx = FakeContext(
        run_id="run-metric-bug",
        task_lm=RecordingDummyLM([{"label": "A"}, {"label": "A"}]),
        reflection_lm=RecordingDummyLM([]),
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation, fail_on_sample_id="v2"),
    )

    with pytest.raises(ValueError, match="scorer bug on v2"):
        search(task, ctx)


def test_search_guard_surfaces_program_exception_before_metric() -> None:
    class _BrokenReview(_SinglePredictModule):
        def forward(self, review: str, synopsis: str = "") -> dspy.Prediction:
            if review == "BOOM":
                raise RuntimeError("feature conversion failed")
            return super().forward(review=review, synopsis=synopsis)

    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train", "A")]
    val = [_make_example("v1", "ok", "A"), _make_example("v2", "BOOM", "A")]

    # Test both instance and objective frontiers (GEPA loses cause under objective frontier!)
    for frontier, objs in (
        ("instance", ()),
        ("objective", (FakeRecallObjective("recall_A", "completeness", "A"),)),
    ):
        eval_policy = EvaluationPolicy(objectives=objs)
        task = ClassificationTask(
            program=_BrokenReview(),
            targets=targets,
            dataset=Dataset(train=train, validation=val),
            evaluation=eval_policy,
            optimizer=GEPAConfig(
                max_metric_calls=4,
                reflection_minibatch_size=1,
                frontier_type=frontier,
            ),
        )
        ctx = FakeContext(
            run_id=f"run-prog-bug-{frontier}",
            task_lm=RecordingDummyLM([{"label": "A"}, {"label": "A"}]),
            reflection_lm=RecordingDummyLM([]),
            sample_evaluator=FakeSampleEvaluator(targets, eval_policy),
        )
        with pytest.raises(RuntimeError, match="feature conversion failed"):
            search(task, ctx)
        # No fake candidate_validated event should be emitted after fatal error
        assert not any(stage == "candidate_validated" for stage, _ in ctx.events)


def test_search_proposal_failure_blocks_gepa_retry_and_fails_run() -> None:
    """Empty instruction from reflection LM must call reflection LM ONCE and fail search."""
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train", "B")]
    val = [_make_example("v1", "val1", "A"), _make_example("v2", "val2", "A")]

    task_lm = RecordingDummyLM([{"label": x} for x in "ABA"])
    refl_lm = RecordingDummyLM([{"new_instruction": ""}, {"new_instruction": ""}])
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
    )
    ctx = FakeContext(
        run_id="run-empty-proposal",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )

    with pytest.raises(ValueError, match="empty instruction"):
        search(task, ctx)

    # Guard must intercept GEPA's _propose_texts_batch_safe item-by-item retry
    assert len(refl_lm.recorded_messages) == 1


def test_search_tolerates_failing_progress_listener() -> None:
    targets = _single_target(("A", "C"))
    train = [_make_example("tr-1", "train", "C")]
    val = [_make_example("v1", "val", "A")]
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
    )
    ctx = FakeContext(
        run_id="run-emit-fail",
        task_lm=RecordingDummyLM([{"label": x} for x in "AACA"]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Improve rules."}]),
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
        fail_emit=True,
    )

    result = search(task, ctx)
    assert len(result.candidates) == 2
    assert result.statistics.metric_calls == 4


# ---------------------------------------------------------------------------
# 4. Multi-objective frontier, ClassificationJSONAdapter denominator preservation
# ---------------------------------------------------------------------------


def test_search_multiobjective_preserves_denominator_with_classification_adapter() -> None:
    """Adapter normalizes invalid label on child valset so recall/valid drop to 0.5, not 1.0."""
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train", "B")]
    val = [_make_example("v1", "val1", "A"), _make_example("v2", "val2", "A")]

    program = _StrictLiteralModule()
    adapter = _NormalizingTaskAdapter(allowed_labels=("A", "B"))
    eval_policy = EvaluationPolicy(
        objectives=(
            FakeValidObjective("valid"),
            FakeRecallObjective("recall_A", "completeness", "A"),
        )
    )
    task = ClassificationTask(
        program=program,
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=eval_policy,
        optimizer=GEPAConfig(
            max_metric_calls=6,
            reflection_minibatch_size=1,
            frontier_type="objective",
            seed=42,
        ),
    )
    # Seed val: A, B -> valid=1.0, recall_A=0.5
    # Parent train: A (0.0); Child train: B (1.0)
    # Child val: D (INVALID_LABEL -> valid=0, recall_A=0), A (1.0) -> valid=0.5, recall_A=0.5
    task_lm = RecordingDummyLM([{"label": p} for p in "ABABDA"])
    refl_lm = RecordingDummyLM([{"new_instruction": "Check evidence carefully."}])
    ctx = FakeContext(
        run_id="run-obj-denom",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        task_adapter=adapter,
        sample_evaluator=FakeSampleEvaluator(targets, eval_policy),
    )

    result = search(task, ctx)

    assert len(result.candidates) == 2
    assert result.candidates[0].objective_scores == {"valid": 1.0, "recall_A": 0.5}
    assert result.candidates[1].objective_scores == {"valid": 0.5, "recall_A": 0.5}
    assert result.candidates[1].validation_sample_scores == {"v1": 0.0, "v2": 1.0}


def test_search_sparse_objectives_omit_missing_keys_and_reject_all_empty() -> None:
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train", "B")]
    val = [_make_example("v1", "val1", "A"), _make_example("v2", "val2", "B")]

    # Partial missing key (precision_A omitted when A not predicted, recall_A present) -> allowed
    eval_both = EvaluationPolicy(
        objectives=(
            FakePrecisionObjective("precision_A", "completeness", "A"),
            FakeRecallObjective("recall_A", "completeness", "A"),
        )
    )
    task_both = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=eval_both,
        optimizer=GEPAConfig(
            max_metric_calls=6,
            reflection_minibatch_size=1,
            frontier_type="hybrid",
            seed=42,
        ),
    )
    ctx_both = FakeContext(
        run_id="run-sparse-hybrid",
        task_lm=RecordingDummyLM([{"label": p} for p in "ABABBB"]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Refined."}]),
        sample_evaluator=FakeSampleEvaluator(targets, eval_both),
    )
    res_both = search(task_both, ctx_both)
    assert res_both.candidates[0].objective_scores == {"precision_A": 1.0, "recall_A": 1.0}
    # Child predicts BB -> precision_A must stay OMITTED, NOT zero-filled!
    assert res_both.candidates[1].objective_scores == {"recall_A": 0.0}
    assert "precision_A" not in res_both.candidates[1].objective_scores

    # All-empty objectives (only precision_A, child never predicts A) -> must fail
    eval_prec_only = EvaluationPolicy(
        objectives=(FakePrecisionObjective("precision_A", "completeness", "A"),)
    )
    task_prec = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=eval_prec_only,
        optimizer=GEPAConfig(
            max_metric_calls=6,
            reflection_minibatch_size=1,
            frontier_type="objective",
            seed=42,
        ),
    )
    ctx_prec = FakeContext(
        run_id="run-all-empty-obj",
        task_lm=RecordingDummyLM([{"label": p} for p in "ABABBB"]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Refined."}]),
        sample_evaluator=FakeSampleEvaluator(targets, eval_prec_only),
    )
    with pytest.raises(ValueError, match="objective_scores"):
        search(task_prec, ctx_prec)


def test_search_advisory_when_objectives_not_voting() -> None:
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train", "B")]
    val = [_make_example("v1", "val1", "A")]
    eval_policy = EvaluationPolicy(
        objectives=(FakeRecallObjective("recall_A", "completeness", "A"),)
    )
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=eval_policy,
        optimizer=GEPAConfig(
            max_metric_calls=2,
            reflection_minibatch_size=1,
            frontier_type="instance",
        ),
    )
    ctx = FakeContext(
        run_id="run-advisory",
        task_lm=RecordingDummyLM([{"label": "A"}, {"label": "B"}]),
        reflection_lm=RecordingDummyLM([]),
        sample_evaluator=FakeSampleEvaluator(targets, eval_policy),
    )
    search(task, ctx)
    assert any(
        stage == "search_advisory" and d.get("code") == "OBJECTIVES_NOT_VOTING"
        for stage, d in ctx.events
    )


# ---------------------------------------------------------------------------
# 5. Multi-predictor ("all" selector) and official GEPA Merge (use_merge=True)
# ---------------------------------------------------------------------------


def test_search_two_predictors_component_selector_all() -> None:
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train", "B")]
    val = [_make_example("v1", "val1", "A")]

    # Each forward call makes 2 LM calls: step1 (cue) + step2 (label)
    # Seed val (A=1), parent train (A=0), child train (B=1), child val (A=1) -> 8 task calls
    answers = [
        {"cue": "c0"}, {"label": "A"},
        {"cue": "c1"}, {"label": "A"},
        {"cue": "c2"}, {"label": "B"},
        {"cue": "c3"}, {"label": "A"},
    ]
    task_lm = RecordingDummyLM(answers)
    refl_lm = RecordingDummyLM(
        [
            {"new_instruction": "Step 1 updated: extract concise cue."},
            {"new_instruction": "Step 2 updated: decide label from cue."},
        ]
    )
    task = ClassificationTask(
        program=_TwoStepModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=4,
            reflection_minibatch_size=1,
            component_selector="all",
            use_merge=False,
            seed=0,
        ),
    )
    ctx = FakeContext(
        run_id="run-two-step-all",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )

    result = search(task, ctx)

    assert len(result.candidates) == 2
    assert len(refl_lm.recorded_messages) == 2
    # Verify step1 reflection contract mentions cue and NOT final label choices A, B
    step1_msg = str(refl_lm.recorded_messages[0])
    step2_msg = str(refl_lm.recorded_messages[1])
    assert "Component: step1" in step1_msg
    assert "one of: A, B" not in step1_msg
    assert "Component: step2" in step2_msg
    assert "one of: A, B" in step2_msg

    child = result.candidates[1].program
    assert child is not None
    assert "Step 1 updated" in child.step1.signature.instructions
    assert "Step 2 updated" in child.step2.signature.instructions


class _InstructionDependentTwoStepLM(DummyLM):
    """Deterministic LM whose label depends on which step instructions are active.

    Enables testing real official GEPA MergeProposer:
    - Seed (S1_0, S2_0): wins VAL_4 only (0.2) -> stays on Pareto front via VAL_4
    - Child 1 (S1_1, S2_0): wins VAL_0, VAL_1 (0.4), loses VAL_4 -> on Pareto front
    - Child 2 (S1_0, S2_1): wins VAL_2, VAL_3 (0.4), loses VAL_4 -> on Pareto front
    - Merged (S1_1, S2_1): wins VAL_0..VAL_4 (1.0) -> merges parents (1, 2)!
    """

    def __init__(self) -> None:
        super().__init__([{"label": "A"}])
        self.calls: int = 0
        self._engine_spec._complete_messages = self._handle_messages

    def _handle_messages(self, messages):
        import json

        from dspy.lm15 import Message, Response, TextPart, Usage

        self.calls += 1
        text = str(messages)
        if '"cue"' in text and '"label"' not in text:
            payload = {"cue": "GOOD_CUE" if "S1_IMPROVED" in text else "RAW_CUE"}
        else:
            s1_good = "GOOD_CUE" in text
            s2_good = "S2_IMPROVED" in text
            if "TR_A" in text:
                label = "A" if (s1_good or s2_good) else "B"
            elif "TR_B" in text:
                label = "B" if (s1_good or s2_good) else "A"
            elif "VAL_0" in text or "VAL_1" in text:
                label = "A" if s1_good else "B"
            elif "VAL_2" in text or "VAL_3" in text:
                label = "A" if s2_good else "B"
            else:  # VAL_4: seed and merged win, single-step children lose
                label = "A" if (s1_good == s2_good) else "B"
            payload = {"label": label}

        return Response(
            id=None,
            model="dummy",
            message=Message.assistant([TextPart(json.dumps(payload))]),
            finish_reason="stop",
            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
        )


def test_search_official_merge_combines_two_parents() -> None:
    targets = _single_target(("A", "B"))
    train = [
        _make_example("tr-1", "TR_A", "A"),
        _make_example("tr-2", "TR_B", "B"),
    ]
    val = [_make_example(f"val-{i}", f"VAL_{i}", "A") for i in range(5)]

    class _SmartReflectionLM(DummyLM):
        def __init__(self) -> None:
            super().__init__([{"new_instruction": "fallback"}])
            self.calls = 0
            self._engine_spec._complete_messages = self._handle_messages

        def _handle_messages(self, messages):
            import json

            from dspy.lm15 import Message, Response, TextPart, Usage

            self.calls += 1
            text = str(messages)
            if "Component: step1" in text:
                instr = "S1_IMPROVED: extract decisive cue."
            else:
                instr = "S2_IMPROVED: decide label using cue."
            return Response(
                id=None,
                model="dummy-refl",
                message=Message.assistant([TextPart(json.dumps({"new_instruction": instr}))]),
                finish_reason="stop",
                usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
            )

    task_lm = _InstructionDependentTwoStepLM()
    refl_lm = _SmartReflectionLM()

    task = ClassificationTask(
        program=_TwoStepModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=40,
            reflection_minibatch_size=1,
            component_selector="round_robin",
            use_merge=True,
            max_merge_invocations=5,
            seed=0,
        ),
    )
    ctx = FakeContext(
        run_id="run-merge-1",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )

    result = search(task, ctx)

    merged_candidates = [c for c in result.candidates if len(c.parent_ids) == 2]
    assert merged_candidates, (
        f"Expected at least one merged candidate with 2 parents; "
        f"got candidates={[(c.candidate_id, c.parent_ids, c.validation_score) for c in result.candidates]}, "
        f"iterations={result.iterations}"
    )
    merged = merged_candidates[0]
    assert merged.validation_score == 1.0
    assert merged.program is not None
    assert "S1_IMPROVED" in merged.program.step1.signature.instructions
    assert "S2_IMPROVED" in merged.program.step2.signature.instructions

    merge_iters = [it for it in result.iterations if it.branch == "MERGE"]
    assert merge_iters
    accepted_merges = [it for it in merge_iters if it.outcome == "ACCEPTED"]
    assert accepted_merges
    # Merge iterations have NO training minibatches (they evaluate valset overlap subsample)
    assert accepted_merges[0].minibatches == ()
    assert accepted_merges[0].candidate_id == merged.candidate_id
    assert len(accepted_merges[0].parent_ids) == 2

    # Merge acceptance must be counted once (not double-counted as reflective proposal)
    assert result.statistics.merge_accepted == len(accepted_merges)
    assert (
        result.statistics.accepted_proposals + result.statistics.merge_accepted
        == len(result.candidates) - 1
    )


# ---------------------------------------------------------------------------
# 6. Pre-flight configuration validation (zero LM calls)
# ---------------------------------------------------------------------------


def test_search_rejects_invalid_configs_before_any_lm_call() -> None:
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "r1", "A")]
    val = [_make_example("v1", "r2", "A"), _make_example("v2", "r3", "A")]

    def run_invalid(
        *,
        optimizer: GEPAConfig | None = None,
        evaluation: EvaluationPolicy | None = None,
        program: dspy.Module | None = None,
        dataset: Dataset | None = None,
        stop_condition: Any = None,
    ) -> None:
        task_lm = RecordingDummyLM([{"label": "A"}])
        refl_lm = RecordingDummyLM([{"new_instruction": "x"}])
        ev = evaluation or EvaluationPolicy()
        t = ClassificationTask(
            program=program or _SinglePredictModule(),
            targets=targets,
            dataset=dataset or Dataset(train=train, validation=val),
            evaluation=ev,
            optimizer=optimizer or GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1),
        )
        ctx = FakeContext(
            run_id="run-invalid",
            task_lm=task_lm,
            reflection_lm=refl_lm,
            sample_evaluator=FakeSampleEvaluator(targets, ev),
        )
        with pytest.raises((ValueError, TypeError)):
            search(t, ctx, stop_condition=stop_condition)
        assert len(task_lm.recorded_messages) == 0
        assert len(refl_lm.recorded_messages) == 0

    # Budget <= valset size or <= 0
    run_invalid(optimizer=GEPAConfig(max_metric_calls=0, reflection_minibatch_size=1))
    run_invalid(optimizer=GEPAConfig(max_metric_calls=2, reflection_minibatch_size=1))
    # Minibatch > trainset or < 1
    run_invalid(optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=0))
    run_invalid(optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=2))
    # Unsupported frontier / selector / selection strategy
    run_invalid(optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1, frontier_type="cartesian"))
    run_invalid(optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1, component_selector="bad"))
    run_invalid(
        optimizer=GEPAConfig(
            max_metric_calls=5, reflection_minibatch_size=1, candidate_selection_strategy="bad"
        )
    )
    # objective/hybrid frontier without objectives
    run_invalid(optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1, frontier_type="objective"))
    run_invalid(optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1, frontier_type="hybrid"))
    # Recall objective with zero gold support in validation (val has only A, recall asks for B)
    run_invalid(
        evaluation=EvaluationPolicy(objectives=(FakeRecallObjective("recall_B", "completeness", "B"),)),
        optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1, frontier_type="objective"),
    )
    # use_merge=True with single predictor or non-positive max_merge_invocations
    run_invalid(optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1, use_merge=True))
    run_invalid(
        program=_TwoStepModule(),
        optimizer=GEPAConfig(
            max_metric_calls=5,
            reflection_minibatch_size=1,
            use_merge=True,
            max_merge_invocations=0,
        ),
    )
    # Predictor with explicitly bound LM
    bound_prog = _SinglePredictModule()
    bound_prog.classify.lm = DummyLM([{"label": "A"}])
    run_invalid(program=bound_prog)
    # Duplicate validation sample_ids
    dup_val = [_make_example("dup", "r2", "A"), _make_example("dup", "r3", "B")]
    run_invalid(dataset=Dataset(train=train, validation=dup_val))
    # Invalid stop_condition
    run_invalid(stop_condition="not_callable")
    # Blank ReflectionConfig.additional_instructions
    with pytest.raises(ValueError):
        ReflectionConfig(additional_instructions="   ")


def test_search_integrates_with_real_sample_evaluator_and_metrics() -> None:
    """Exercise default lazy import of _evaluation.SampleEvaluator with real scorers & objectives."""
    from sprint.engine.metrics import Precision, Recall, ValidOutputRate
    from sprint.engine.scoring import MatrixScorer

    target = ClassificationTarget("completeness", ("A", "B"))
    targets = (target,)
    matrix = {"A": {"A": 1.0, "B": 0.4}, "B": {"A": 0.0, "B": 1.0}}
    eval_policy = EvaluationPolicy(
        scorers={target.name: MatrixScorer(matrix)},
        objectives=(
            ValidOutputRate(),
            Precision(target, "A"),
            Recall(target, "A"),
        ),
    )
    train = [_make_example("tr-1", "r-tr", "B")]
    val = [_make_example("v1", "r-v1", "A"), _make_example("v2", "r-v2", "B")]

    # Seed val: A (1.0), A (0.0) -> avg 0.5, valid=1.0, P(A)=0.5, R(A)=1.0
    # Parent train: A (0.0); Child train: B (1.0)
    # Child val: A (1.0), B (1.0) -> avg 1.0, valid=1.0, P(A)=1.0, R(A)=1.0
    task_lm = RecordingDummyLM([{"label": p} for p in "AAABAB"])
    refl_lm = RecordingDummyLM([{"new_instruction": "Distinguish A and B carefully."}])

    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=eval_policy,
        optimizer=GEPAConfig(
            max_metric_calls=6,
            reflection_minibatch_size=1,
            frontier_type="objective",
            seed=7,
        ),
    )
    # sample_evaluator=None -> forces _integrations.gepa to instantiate real _evaluation.SampleEvaluator
    ctx = FakeContext(
        run_id="run-real-evaluator",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=None,
    )

    result = search(task, ctx)

    assert len(result.candidates) == 2
    assert result.optimizer_best_id == "1"
    assert result.candidates[0].validation_score == pytest.approx(0.5)
    assert result.candidates[0].objective_scores == {
        "valid_output_rate": 1.0,
        "precision:completeness:A": 0.5,
        "recall:completeness:A": 1.0,
    }
    assert result.candidates[1].validation_score == pytest.approx(1.0)
    assert result.candidates[1].objective_scores == {
        "valid_output_rate": 1.0,
        "precision:completeness:A": 1.0,
        "recall:completeness:A": 1.0,
    }

    # Zero-support validation pre-check with real metrics.Recall
    val_only_b = [_make_example("v1", "r-v1", "B")]
    bad_task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val_only_b),
        evaluation=EvaluationPolicy(objectives=(Recall(target, "A"),)),
        optimizer=GEPAConfig(
            max_metric_calls=4,
            reflection_minibatch_size=1,
            frontier_type="objective",
        ),
    )
    bad_lm = RecordingDummyLM([{"label": "B"}])
    with pytest.raises(ValueError, match="requires at least one validation example"):
        search(
            bad_task,
            FakeContext(run_id="run-zero-recall", task_lm=bad_lm, reflection_lm=RecordingDummyLM([])),
        )
    assert len(bad_lm.recorded_messages) == 0


def test_search_isolates_dspy_settings_trace() -> None:
    """search() must bind trace=[] in dspy.context so outer shared trace lists stay untouched."""
    targets = _single_target(("A", "C"))
    train = [_make_example("tr-1", "review-tr", "C")]
    val = [_make_example("val-1", "review-val", "A")]

    task_lm = RecordingDummyLM([{"label": p} for p in ("A", "A", "C", "A")])
    refl_lm = RecordingDummyLM([{"new_instruction": "Updated rule."}])
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
    )
    ctx = FakeContext(
        run_id="run-trace-isolation",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )

    outer_trace: list[Any] = []
    with dspy.context(trace=outer_trace):
        result = search(task, ctx)

    assert len(result.candidates) == 2
    assert outer_trace == []


def test_search_rejects_custom_module_overriding_call() -> None:
    """Reject Modules overriding __call__ so exceptions cannot bypass DSPy callback guards."""

    class _BadRootModule(_SinglePredictModule):
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom before super")

    class _BadChildModule(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pred = dspy.Predict("review, synopsis -> label")

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("child boom before super")

        def forward(self, review: str, synopsis: str = "") -> Any:
            return self.pred(review=review, synopsis=synopsis)

    class _WrapperWithBadChild(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.child = _BadChildModule()

        def forward(self, review: str, synopsis: str = "") -> Any:
            return self.child(review=review, synopsis=synopsis)

    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "r1", "A")]
    val = [_make_example("v1", "r2", "A")]

    for prog in (_BadRootModule(), _WrapperWithBadChild()):
        task_lm = RecordingDummyLM([{"label": "A"}])
        refl_lm = RecordingDummyLM([])
        task = ClassificationTask(
            program=prog,
            targets=targets,
            dataset=Dataset(train=train, validation=val),
            evaluation=EvaluationPolicy(),
            optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
        )
        ctx = FakeContext(
            run_id="run-bad-call",
            task_lm=task_lm,
            reflection_lm=refl_lm,
            sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
        )
        with pytest.raises(ValueError, match="Custom __call__ override"):
            search(task, ctx)
        assert len(task_lm.recorded_messages) == 0


def test_search_default_adapter_normalizes_empty_json_without_aborting() -> None:
    """When context.task_adapter is None, default ClassificationJSONAdapter handles {} cleanly."""
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "r-tr", "B")]
    val = [_make_example("v1", "r-v1", "A"), _make_example("v2", "r-v2", "A")]

    eval_policy = EvaluationPolicy(
        objectives=(
            FakeValidObjective("valid"),
            FakeRecallObjective("recall_A", "completeness", "A"),
        )
    )
    # Seed val: {} (MISSING_LABEL -> score 0.0, valid=0, recall_A=0), {"label": "A"} (1.0)
    # Parent train: {"label": "A"} (0.0); Child train: {"label": "B"} (1.0)
    # Child val: {"label": "A"}, {"label": "A"} -> score 1.0, valid=1.0, recall_A=1.0
    task_lm = RecordingDummyLM([{}, {"label": "A"}, {"label": "A"}, {"label": "B"}, {"label": "A"}, {"label": "A"}])
    refl_lm = RecordingDummyLM([{"new_instruction": "Always emit A or B."}])

    task = ClassificationTask(
        program=_StrictLiteralModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=eval_policy,
        optimizer=GEPAConfig(
            max_metric_calls=6,
            reflection_minibatch_size=1,
            frontier_type="objective",
            seed=42,
        ),
    )
    ctx = FakeContext(
        run_id="run-default-adapter-empty-json",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        task_adapter=None,
        sample_evaluator=FakeSampleEvaluator(targets, eval_policy),
    )

    result = search(task, ctx)

    assert len(result.candidates) == 2
    assert result.candidates[0].validation_score == pytest.approx(0.5)
    assert result.candidates[0].objective_scores == {"valid": 0.5, "recall_A": 0.5}
    assert result.candidates[1].validation_score == pytest.approx(1.0)
    assert result.candidates[1].objective_scores == {"valid": 1.0, "recall_A": 1.0}


# ---------------------------------------------------------------------------
# 7. Precomputed seed validation reuse & max_metric_calls budget release
# ---------------------------------------------------------------------------


def _make_seed_records(
    targets: tuple[ClassificationTarget, ...],
    val: list[dspy.Example],
    predicted_labels: list[str],
    *,
    status: PredictionStatus = PredictionStatus.VALID,
    candidate_id: str = "prior-eval",
) -> tuple[PredictionRecord, ...]:
    evaluator = FakeSampleEvaluator(targets, EvaluationPolicy())
    records: list[PredictionRecord] = []
    for example, label in zip(val, predicted_labels, strict=True):
        pred = dspy.Prediction(label=label, output_status=status.value)
        rec = evaluator.evaluate(example, pred, status=status, candidate_id=candidate_id)
        records.append(rec)
    return tuple(records)


def test_reused_seed_releases_full_max_metric_calls_budget() -> None:
    """Reused seed spends 0 task-LM calls, allows max_metric_calls <= len(val), and releases full budget."""
    targets = _single_target(("A", "B", "C"))
    train = [_make_example("tr-1", "还是前一本好。", "C")]
    val = [
        _make_example("v1", "val one", "A"),
        _make_example("v2", "val two", "A"),
        _make_example("v3", "val three", "B"),
        _make_example("v4", "val four", "B"),
    ]
    # Precomputed seed: A, B, B, B -> scores [1.0, 0.0, 1.0, 1.0] (avg 0.75)
    seed_records = _make_seed_records(targets, val, ["A", "B", "B", "B"])

    # Budget=2 is strictly <= len(val)=4 (would fail without seed reuse).
    # Exploration spends BOTH metric calls on iteration 1:
    #   1) parent train minibatch (A -> 0.0)
    #   2) child train minibatch (C -> 1.0)
    # No room remains for child validation; an improving minibatch is not a candidate.
    task_lm = RecordingDummyLM([{"label": p} for p in ("A", "C", "A", "A", "B", "B")])
    refl_lm = RecordingDummyLM([{"new_instruction": "Distinguish A and B precisely."}])

    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=2,
            reflection_minibatch_size=1,
            use_merge=False,
            seed=42,
        ),
    )

    # Without precomputed seed, max_metric_calls=2 <= len(val)=4 must be rejected.
    ctx_rejected = FakeContext(
        run_id="run-budget-no-reuse",
        task_lm=RecordingDummyLM([{"label": "A"}]),
        reflection_lm=RecordingDummyLM([]),
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )
    with pytest.raises(ValueError, match="greater than validation set size"):
        search(task, ctx_rejected)
    assert len(ctx_rejected.task_lm.recorded_messages) == 0

    seen_snapshots: list[SearchSnapshot] = []
    ctx = FakeContext(
        run_id="run-budget-reused",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
    )
    result = search(
        task,
        ctx,
        stop_condition=lambda snap: (seen_snapshots.append(snap), False)[1],
        precomputed_seed_validation=seed_records,
    )

    assert len(task_lm.recorded_messages) == 2
    assert len(refl_lm.recorded_messages) == 1
    (c0,) = result.candidates
    assert c0.validation_score == pytest.approx(0.75)
    assert c0.validation_sample_scores == {"v1": 1.0, "v2": 0.0, "v3": 1.0, "v4": 1.0}
    assert c0.discovery_metric_calls == 0

    stats = result.statistics
    assert stats.budget_limit == 2
    assert stats.metric_calls == 2
    assert stats.num_full_val_evals == 0
    assert stats.stop_reason == "BUDGET"
    assert stats.budget_exhausted_iterations == 1
    assert stats.skipped_iterations == 0
    assert result.iterations[-1].outcome == "BUDGET_EXHAUSTED"
    assert stats.rejected_proposals == stats.accepted_proposals == 0
    assert [s.metric_calls for s in seen_snapshots] == [0, 2]
    budget_events = [d["metric_calls"] for stage, d in ctx.events if stage == "budget_updated"]
    assert budget_events == [1, 2]


@pytest.mark.parametrize("budget", [6, 11, 12])
def test_ten_reused_rows_require_full_validation_before_publication(budget, monkeypatch):
    from sprint.engine._evaluation import SampleEvaluator

    val = [_make_example(f"v{i}", f"validation {i}", "B") for i in range(10)]
    task = ClassificationTask(
        program=_SinglePredictModule(),
        targets=_single_target(),
        dataset=Dataset(
            train=[_make_example("train", "train", "C")],
            validation=val,
            test=[_make_example("test", "NEVER_SEARCH", "A")],
        ),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=budget, reflection_minibatch_size=1),
    )
    records = _make_seed_records(task.targets, val, ["A"] * 10)
    ctx = FakeContext(
        run_id="reused-ten",
        task_lm=RecordingDummyLM([{"label": x} for x in "AC" + "B" * 10]),
        reflection_lm=RecordingDummyLM([{"new_instruction": "Better."}]),
        runtime=RuntimeConfig(capture_search_predictions=True),
    )
    scores = []
    evaluate = SampleEvaluator.evaluate

    def counted(self, gold, pred, **kwargs):
        scores.append(gold.sample_id)
        return evaluate(self, gold, pred, **kwargs)

    monkeypatch.setattr(SampleEvaluator, "evaluate", counted)
    snapshots = []

    def observe(snapshot):
        snapshots.append(snapshot)
        return False

    result = search(
        task, ctx, precomputed_seed_validation=records,
        stop_condition=observe,
    )
    accepted = budget == 12
    total = 12 if accepted else 2
    assert len(ctx.task_lm.recorded_messages) == total
    assert scores == ["train", "train"] + ([v.sample_id for v in val] if accepted else [])
    assert "NEVER_SEARCH" not in str(ctx.task_lm.recorded_messages + ctx.reflection_lm.recorded_messages)
    assert result.statistics.metric_calls == total
    assert result.statistics.stop_reason == "BUDGET"
    assert result.statistics.num_full_val_evals == int(accepted)
    assert result.statistics.iterations == 1
    assert [s.metric_calls for s in snapshots] == [0, total]
    assert [c.discovery_metric_calls for c in result.candidates] == ([0, 2] if accepted else [0])
    assert [d["metric_calls"] for s, d in ctx.events if s == "budget_updated"] == (
        [1, 2, 12] if accepted else [1, 2]
    )
    ids = ["0", "1"] if accepted else ["0"]
    assert [d["candidate_id"] for s, d in ctx.events if s == "candidate_validated"] == ids
    assert set(result.validation_records) == set(ids)
    assert all(len(rows) == 10 for rows in result.validation_records.values())
    assert ctx.events[-1] == (
        "search_stopped", {"reason": "BUDGET", "metric_calls": total, "candidate_count": len(ids)}
    )


def test_reused_seed_with_capture_objectives_and_demo_inheritance() -> None:
    """Seed reuse integrates with ValidationCapture, objective reconstruction, and demo inheritance."""
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "train item", "B")]
    val = [
        _make_example("v1", "val one", "A"),
        _make_example("v2", "val two", "B"),
    ]
    eval_policy = EvaluationPolicy(
        objectives=(
            FakePrecisionObjective("precision_A", "completeness", "A"),
            FakeRecallObjective("recall_A", "completeness", "A"),
        )
    )
    evaluator = FakeSampleEvaluator(targets, eval_policy)
    # Seed predicts B, B -> precision_A omitted (sparse), recall_A=0.0, avg score=0.5.
    seed_records = (
        replace_rec := evaluator.evaluate(val[0], dspy.Prediction(label="B"), candidate_id="old"),
        evaluator.evaluate(val[1], dspy.Prediction(label="B"), candidate_id="old"),
    )
    assert replace_rec.score == 0.0

    # Attach a few-shot demo to the seed predictor; derived candidate MUST inherit it.
    student = _SinglePredictModule(instructions="Initial seed rule.")
    demo = dspy.Example(review="demo review", synopsis="", label="A").with_inputs(
        "review", "synopsis"
    )
    student.classify.demos = [demo]

    # Only exploration calls: parent train (B -> 1.0) is perfect -> SKIPPED? Make parent train A (0.0).
    task_lm = RecordingDummyLM([{"label": p} for p in ("A", "B", "A", "B")])
    refl_lm = RecordingDummyLM([{"new_instruction": "Updated rule inheriting demos."}])
    task = ClassificationTask(
        program=student,
        targets=targets,
        dataset=Dataset(train=train, validation=val, version="v1"),
        evaluation=eval_policy,
        optimizer=GEPAConfig(
            max_metric_calls=4,
            reflection_minibatch_size=1,
            frontier_type="hybrid",
            seed=7,
        ),
    )
    ctx = FakeContext(
        run_id="run-reused-capture",
        task_lm=task_lm,
        reflection_lm=refl_lm,
        runtime=RuntimeConfig(capture_search_predictions=True),
        sample_evaluator=evaluator,
    )

    result = GEPARunner().run(task, ctx, precomputed_seed_validation=seed_records)

    assert len(task_lm.recorded_messages) == 4  # 0 for seed!
    assert len(result.candidates) == 2
    assert result.candidates[0].objective_scores == {"recall_A": 0.0}
    assert "precision_A" not in result.candidates[0].objective_scores
    assert result.candidates[1].objective_scores == {"precision_A": 1.0, "recall_A": 1.0}

    # Derived candidate inherits seed predictor demos while updating instructions.
    child_prog = result.candidates[1].program
    assert child_prog is not None
    assert "Updated rule inheriting demos." in child_prog.classify.signature.instructions
    assert len(child_prog.classify.demos) == 1
    assert child_prog.classify.demos[0].review == "demo review"

    # ValidationCapture seals candidate "0" from precomputed records and "1" from live eval.
    assert result.validation_records is not None
    assert result.validation_dataset_version == "v1"
    assert set(result.validation_records) == {"0", "1"}
    assert [r.candidate_id for r in result.validation_records["0"]] == ["0", "0"]
    assert [r.sample_id for r in result.validation_records["0"]] == ["v1", "v2"]
    assert all(r.rationale is None for r in result.validation_records["0"])
    assert [r.sample_id for r in result.validation_records["1"]] == ["v1", "v2"]
    assert result.statistics.num_full_val_evals == 1


def test_reused_seed_rejects_invalid_records_before_any_lm_call() -> None:
    targets = _single_target(("A", "B"))
    train = [_make_example("tr-1", "r-tr", "B")]
    val = [_make_example("v1", "r-v1", "A"), _make_example("v2", "r-v2", "B")]
    good = _make_seed_records(targets, val, ["A", "B"])

    bad_cases: list[Any] = [
        good[:1],  # missing sample_id
        (*good, good[0]),  # duplicate sample_id
        (
            good[0],
            PredictionRecord(
                candidate_id="x",
                sample_id="v2",
                entity_ids={},
                gold={"completeness": "A"},  # gold mismatch (val has B)
                predicted={"completeness": "A"},
                status=PredictionStatus.VALID,
                score=1.0,
                target_scores={"completeness": 1.0},
            ),
        ),
        "not-a-sequence-of-records",
        (object(), object()),
    ]
    for bad in bad_cases:
        task_lm = RecordingDummyLM([{"label": "A"}])
        refl_lm = RecordingDummyLM([])
        task = ClassificationTask(
            program=_SinglePredictModule(),
            targets=targets,
            dataset=Dataset(train=train, validation=val),
            evaluation=EvaluationPolicy(),
            optimizer=GEPAConfig(max_metric_calls=1, reflection_minibatch_size=1),
        )
        ctx = FakeContext(
            run_id="run-bad-seed",
            task_lm=task_lm,
            reflection_lm=refl_lm,
            sample_evaluator=FakeSampleEvaluator(targets, task.evaluation),
        )
        with pytest.raises((ValueError, TypeError)):
            search(task, ctx, precomputed_seed_validation=bad)
        assert len(task_lm.recorded_messages) == 0
        assert len(refl_lm.recorded_messages) == 0

    # Zero budget must still be rejected even when seed is reused.
    task_zero = ClassificationTask(
        program=_SinglePredictModule(),
        targets=targets,
        dataset=Dataset(train=train, validation=val),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=0, reflection_minibatch_size=1),
    )
    ctx_zero = FakeContext(
        run_id="run-zero-budget",
        task_lm=RecordingDummyLM([]),
        reflection_lm=RecordingDummyLM([]),
        sample_evaluator=FakeSampleEvaluator(targets, task_zero.evaluation),
    )
    with pytest.raises(ValueError, match="positive integer"):
        search(task_zero, ctx_zero, precomputed_seed_validation=good)
