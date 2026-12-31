"""Read-only preparation, request snapshots and sample budgets (INV-001/002/004/008/009/012/013)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import Mock, patch

import dspy
import pytest
from test_baseline_reuse import _build_task, _make_gateway, _StubModelGateway
from test_baseline_reuse import _row as _plain_row
from test_managed import _FaultyStorage, _make_standard_task, _row

from sprint.engine import (
    DiagnosticPolicy,
    ExecutionControl,
    GEPAConfig,
    InferenceSpec,
    ModelCapabilities,
    NumericRange,
    PredictionInput,
    PredictionStatus,
    ReviewDecision,
    SampleSetPlan,
    SprintEngine,
    TargetSignal,
    Task,
)
from sprint.engine._persistence import Repository
from sprint.engine.assets import bind_program, export_spec
from sprint.engine.gateway import compute_model_fingerprint
from sprint.engine.sample_sets import ReviewOutcome
from sprint.engine.storage import MemoryTaskStorage

MODEL_ID = "task-model"
INFERENCE = InferenceSpec()
REFL_MODEL_ID = "reflection-model"
RELABEL = ReviewDecision("tr-1", "completeness", ReviewOutcome.RELABEL, new_label="C")


def _predictions() -> tuple[PredictionInput, PredictionInput]:
    return (
        PredictionInput("va-1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("va-2", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )


@dataclass
class _Case:
    task: Task
    storage: _FaultyStorage
    transport: _StubModelGateway

    def assert_invalid(self, prepare: Callable[[Task], Any]) -> None:
        task = self.task.refresh()
        put = Mock()
        self.storage.on_put_object = put
        self.storage.commit_attempts.clear()
        calls_before = len(self.transport.task_requests)
        refl_before = len(self.transport.reflection_requests)
        plan = prepare(task)
        assert not plan.ok and plan.errors
        with pytest.raises(ValueError):
            plan.execute(control=ExecutionControl("invalid"))
        put.assert_not_called()
        assert self.storage.commit_attempts == []  # includes reserve CAS
        assert task.refresh().revision == task.revision
        assert len(self.transport.task_requests) == calls_before
        assert len(self.transport.reflection_requests) == refl_before


def _seed_prog(task: Task) -> str:
    return task.programs.list().items[0].program_id


@pytest.fixture
def case() -> _Case:
    storage = _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway(["A", "B"] * 6, [])
    engine = SprintEngine(storage=storage, gateway=gateway)
    classification, definition = _make_standard_task(include_test=False, with_rich_policy=False)
    classification.dataset.train.pop()  # two rows, so a minibatch of three is invalid
    task = engine.tasks.create(classification, definition=definition, commit_id="create")
    task.programs.create(task.definition.seed_spec_id, MODEL_ID, inference=INFERENCE)
    return _Case(task.refresh(), storage, transport)


@pytest.mark.parametrize(
    "prepare",
    [
        pytest.param(lambda t: t.evaluate("", split="validation"), id="blank-evaluation-program"),
        pytest.param(lambda t: t.optimize(""), id="blank-optimization-program"),
        pytest.param(lambda t: t.optimize("missing-prog"), id="unknown-optimization-program"),
        pytest.param(lambda t: t.evaluate(_seed_prog(t), split="train", family_id=" "), id="family"),
        pytest.param(
            lambda t: t.evaluate(_seed_prog(t), split="train", dataset_version=""), id="version"
        ),
        pytest.param(
            lambda t: t.optimize(_seed_prog(t), optimizer=GEPAConfig(10, 3)), id="minibatch"
        ),
        pytest.param(
            lambda t: t.optimize(_seed_prog(t), optimizer=GEPAConfig("10", 1)),
            id="noninteger-budget",
        ),
        pytest.param(
            lambda t: t.optimize(_seed_prog(t), optimizer=GEPAConfig(10, 1, use_merge=True)),
            id="merge",
        ),
        pytest.param(
            lambda t: t.optimize(_seed_prog(t), stop_condition="not callable"), id="stop-condition"
        ),
        pytest.param(lambda t: t.optimize(_seed_prog(t), mode="run"), id="no-test"),
        pytest.param(
            lambda t: t.diagnose(
                SampleSetPlan("train", DiagnosticPolicy("p", min_support={("unknown", "A"): 1}))
            ),
            id="diagnostic-target",
        ),
        pytest.param(
            lambda t: t.datasets.apply_reviews([replace(RELABEL, sample_id="va-1")]),
            id="held-out-review",
        ),
        pytest.param(
            lambda t: t.datasets.apply_reviews([RELABEL], new_version="v1"),
            id="overwrite-reviewed-version",
        ),
        pytest.param(
            lambda t: t.datasets.add_samples([_row("new", "Fresh.", "A")], new_version="v1"),
            id="overwrite-appended-version",
        ),
        pytest.param(
            lambda t: t.datasets.apply_reviews([RELABEL], new_version=""), id="blank-review-version"
        ),
        pytest.param(
            lambda t: t.datasets.add_samples([_row("new", "Fresh.", "A")], new_version=""),
            id="blank-added-version",
        ),
    ],
)
def test_invalid_preparation_never_writes(case: _Case, prepare: Callable[[Task], Any]) -> None:
    case.assert_invalid(prepare)


def _create_twin(
    engine: SprintEngine,
    model_id: str,
    *,
    inference: InferenceSpec = INFERENCE,
    compare: bool,
) -> Task:
    task = engine.tasks.create(_build_task())
    prog = task.programs.create(task.definition.seed_spec_id, model_id, inference=inference)
    task = task.refresh()
    if compare:
        for run in ("one", "two"):
            task.evaluate(prog.program_id, split="validation").execute(control=ExecutionControl(run))
            task = task.refresh()
    return task


@pytest.mark.parametrize("switch_at", ["before-plan", "after-plan"])
@pytest.mark.parametrize(
    "action", ["evaluate", "optimize", "compare", "diagnose", "reviews", "append"]
)
def test_plans_keep_the_task_storage_even_when_revision_and_keys_match(
    action: str, switch_at: str
) -> None:
    first, second = _FaultyStorage(MemoryTaskStorage()), _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway(["A", "B"] * 4, [])
    other_caps = {"other-model": ModelCapabilities(model_id="other-model", revision="r1")}
    other_gateway, _ = _make_gateway(["A", "B"] * 4, [], capabilities=other_caps)
    engine = SprintEngine(storage=first, gateway=gateway)
    original = _create_twin(engine, MODEL_ID, compare=action == "compare")
    orig_prog_id = _seed_prog(original)
    other = _create_twin(
        SprintEngine(storage=second, gateway=other_gateway),
        "other-model",
        compare=action == "compare",
    )
    assert original.revision == other.revision
    second.commit_attempts.clear()
    put = Mock()
    second.on_put_object = put
    if switch_at == "before-plan":
        engine.storage = second
    if action == "evaluate":
        plan = original.evaluate(orig_prog_id, split="validation")
    elif action == "optimize":
        plan = original.optimize(orig_prog_id, stop_condition=lambda _: True)
    elif action == "compare":
        plan = original.compare(["one", "two"])
    elif action == "diagnose":
        plan = original.diagnose(SampleSetPlan("train", DiagnosticPolicy("p")))
    elif action == "reviews":
        plan = original.datasets.apply_reviews([replace(RELABEL, new_label="A")])
    else:
        plan = original.datasets.add_samples([_plain_row("new", "Fresh.", "B")])
    assert plan.ok, plan.errors
    engine.storage = second
    plan.execute(control=ExecutionControl("pinned"))
    expected_fp = compute_model_fingerprint(
        MODEL_ID, gateway.capabilities[MODEL_ID], INFERENCE
    )
    if action in ("evaluate", "optimize"):
        assert [r.model_id for r in transport.task_requests] == [MODEL_ID] * 2
        assert plan.model_fingerprint == expected_fp
    elif action == "compare":
        assert [r.model_id for r in transport.task_requests] == [MODEL_ID] * 4
    else:
        assert not transport.task_requests
    put.assert_not_called()
    assert not second.commit_attempts
    assert original.refresh().revision > original.revision
    assert engine.tasks.get(other.task_id).revision == other.revision
    assert engine.storage is second


def test_old_task_keeps_its_storage_for_program_creation() -> None:
    first, second = MemoryTaskStorage(), MemoryTaskStorage()
    engine = SprintEngine(storage=first)
    original = _create_twin(engine, MODEL_ID, compare=False)
    engine.storage = second
    other = _create_twin(engine, "other-model", compare=False)
    inf_alt = InferenceSpec(temperature=0.1)
    new_program = original.refresh().programs.create(
        original.definition.seed_spec_id, "alt-model", inference=inf_alt
    )
    assert new_program.model_id == "alt-model"
    assert new_program.inference == inf_alt
    assert other.refresh().revision == other.revision


def test_old_task_validation_and_recovery_never_consult_another_storage() -> None:
    storage = MemoryTaskStorage()
    engine = SprintEngine(storage=storage)
    original = _create_twin(engine, MODEL_ID, compare=False)
    unrelated = MemoryTaskStorage()
    engine.storage = unrelated
    with patch.object(unrelated, "read_root", side_effect=AssertionError("wrong storage")):
        assert original.datasets.validate().ok
        with pytest.raises(ValueError, match="not the active run"):
            original.mark_interrupted("inactive", lease_revoked=True, authorized_by="test")


def test_creation_rejects_predictor_override_before_first_put() -> None:
    storage = _FaultyStorage(MemoryTaskStorage())
    put = Mock()
    storage.on_put_object = put
    classification = _build_task()
    classification.program.update_config(temperature=0.7)
    with pytest.raises(ValueError, match="Predictor config"):
        SprintEngine(storage=storage).tasks.create(classification)
    put.assert_not_called()
    assert not storage.commit_attempts


@pytest.mark.parametrize("action", ["evaluate", "optimize"])
def test_legacy_managed_predictor_cannot_override_profile(action: str) -> None:
    storage = _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway([], [])
    engine = SprintEngine(storage=storage, gateway=gateway)
    classification = _build_task()
    task = engine.tasks.create(classification)
    spec_id = task.definition.seed_spec_id
    prog = task.programs.create(spec_id, MODEL_ID, inference=INFERENCE)
    task = task.refresh()
    # Reconstruct a legacy binding with a real, internally consistent spec and digest.
    classification.program.update_config(temperature=0.7)
    repo = Repository(storage, task.task_id)
    spec = export_spec(classification.program, spec_id=spec_id, candidate_id="0")
    repo.root["specs"][spec_id] = repo.put(spec)
    repo.root["programs"][prog.program_id] = repo.put(
        bind_program(prog.program_id, spec, MODEL_ID, INFERENCE)
    )
    repo.commit(task.revision, commit_id="legacy")
    case = _Case(task, storage, transport)
    if action == "evaluate":
        case.assert_invalid(lambda t: t.evaluate(prog.program_id, split="validation"))
    else:
        case.assert_invalid(lambda t: t.optimize(prog.program_id))


@pytest.mark.parametrize(
    ("bad_inference", "expected_fragment"),
    [
        pytest.param(InferenceSpec(temperature=1.5), "temperature", id="temp-out-of-range"),
        pytest.param(InferenceSpec(seed=7), "seed", id="unsupported-seed"),
        pytest.param(
            InferenceSpec(reasoning_effort="medium"), "reasoning_effort", id="bad-reasoning-enum"
        ),
    ],
)
@pytest.mark.parametrize("action", ["evaluate", "optimize"])
def test_param_specs_preflight_rejects_unsupported_or_out_of_range_inference(
    bad_inference: InferenceSpec, expected_fragment: str, action: str
) -> None:
    caps = {
        MODEL_ID: ModelCapabilities(
            model_id=MODEL_ID,
            supports_response_schema=True,
            revision="r1",
            param_specs={
                "temperature": NumericRange(0.0, 1.0),
                "reasoning_effort": frozenset({"low", "high"}),
            },
        )
    }
    storage = _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway([], [], capabilities=caps)
    # Create program offline so preflight (not creation) is exercised.
    offline_engine = SprintEngine(storage=storage)
    task = offline_engine.tasks.create(_build_task())
    prog = task.programs.create(task.definition.seed_spec_id, MODEL_ID, inference=bad_inference)
    live_task = SprintEngine(storage=storage, gateway=gateway).tasks.get(task.task_id)
    storage.commit_attempts.clear()
    put = Mock()
    storage.on_put_object = put
    plan = (
        live_task.evaluate(prog.program_id, split="validation")
        if action == "evaluate"
        else live_task.optimize(prog.program_id)
    )
    assert not plan.ok
    assert any(expected_fragment in err for err in plan.errors)
    with pytest.raises(ValueError, match=expected_fragment):
        plan.execute()
    put.assert_not_called()
    assert storage.commit_attempts == []
    assert not transport.task_requests and not transport.reflection_requests


@pytest.mark.parametrize("action", ["evaluate", "optimize"])
@pytest.mark.parametrize(
    "change",
    [
        {"supports_response_schema": False},
        {"revision": "r2"},
    ],
)
def test_describe_drift_is_rejected_before_reserve(
    action: str, change: dict[str, Any]
) -> None:
    initial = ModelCapabilities(model_id=MODEL_ID, supports_response_schema=True, revision="r1")
    drifted = replace(initial, **change)
    gateway, transport = _make_gateway(["A", "B"], [], capabilities={MODEL_ID: initial})
    storage = _FaultyStorage(MemoryTaskStorage())
    engine = SprintEngine(storage=storage, gateway=gateway)
    task = _create_twin(engine, MODEL_ID, compare=False)
    prog_id = _seed_prog(task)
    plan = (
        task.evaluate(prog_id, split="validation")
        if action == "evaluate"
        else task.optimize(prog_id)
    )
    assert plan.ok, plan.errors
    gateway.capabilities[MODEL_ID] = drifted
    put = Mock()
    storage.on_put_object = put
    storage.commit_attempts.clear()
    with pytest.raises(ValueError, match="route|capabilit|fingerprint|drift"):
        plan.execute()
    put.assert_not_called()
    assert not storage.commit_attempts and not transport.task_requests


@pytest.mark.parametrize(
    "example",
    [
        pytest.param(_row("va-1", "Fresh.", "A", book_id="unique"), id="duplicate-id"),
        pytest.param(_row("new", " Standalone validation review.\n", "A"), id="normalized-leak"),
        pytest.param(_row("new", "Fresh.", "A", book_id="b-va-1"), id="group-leak"),
        pytest.param(
            _row("new", "Fresh.", "A").with_inputs("review", "synopsis", "label"), id="gold"
        ),
        pytest.param(
            _row("new", "Fresh.", "A", metadata={"label_versions": {"completeness": "other"}}),
            id="row-label-version",
        ),
    ],
)
def test_add_samples_validates_the_proposed_snapshot(case: _Case, example: dspy.Example) -> None:
    case.assert_invalid(lambda t: t.datasets.add_samples([example]))


def test_compare_rejects_different_splits_during_preparation(case: _Case) -> None:
    prog_id = _seed_prog(case.task)
    validation = case.task.evaluate(prog_id, split="validation").execute()
    train = case.task.refresh().evaluate(prog_id, split="train").execute()
    case.assert_invalid(lambda t: t.compare([validation.run_id, train.run_id]))


def test_diagnosis_revalidates_mutable_policy_during_preparation(case: _Case) -> None:
    support = {("completeness", "A"): 3}
    samples = SampleSetPlan("train", DiagnosticPolicy("p", min_support=support))
    support[("completeness", "A")] = -1
    case.assert_invalid(lambda t: t.diagnose(samples))


@pytest.mark.parametrize("commit_id", [" ", "create"], ids=["blank", "conflicting"])
@pytest.mark.parametrize("action", ["compare", "diagnose", "apply_reviews", "add_samples"])
def test_offline_commit_identity_checked_before_staging(
    case: _Case, action: str, commit_id: str
) -> None:
    if action == "compare":
        prog_id = _seed_prog(case.task)
        refs = [
            case.task.refresh().evaluate(prog_id, split="validation").execute().run_id
            for _ in range(2)
        ]
        case.assert_invalid(lambda t: t.compare(refs, commit_id=commit_id))
    elif action == "diagnose":
        samples = SampleSetPlan("train", DiagnosticPolicy("p"))
        case.assert_invalid(lambda t: t.diagnose(samples, commit_id=commit_id))
    elif action == "apply_reviews":
        case.assert_invalid(lambda t: t.datasets.apply_reviews([RELABEL], commit_id=commit_id))
    else:
        row = _row("new", "Fresh.", "A")
        case.assert_invalid(lambda t: t.datasets.add_samples([row], commit_id=commit_id))


def test_valid_review_preserves_the_original_snapshot(case: _Case) -> None:
    plan = case.task.datasets.apply_reviews([RELABEL])
    assert plan.ok and plan.new_version == "v2"
    updated = plan.execute()
    assert updated.datasets.get("v2").train[0].label == "C"
    assert updated.datasets.get("v1").train[0].label == "A"
    assert case.task.datasets.get("v1").train[0].label == "A"


def test_review_redelivery_accepts_only_identical_original_commit(case: _Case) -> None:
    def prepare(label: str):
        return case.task.datasets.apply_reviews(
            [replace(RELABEL, new_label=label)], commit_id="review"
        )

    committed = prepare("C").execute()
    retry = prepare("C")
    assert retry.ok, retry.errors
    assert retry.execute().revision == committed.revision
    assert case.task.refresh().revision == committed.revision
    case.assert_invalid(lambda _: prepare("B"))


@pytest.mark.parametrize("change", ["example", "versions"])
def test_add_samples_freezes_nested_example_and_versions(case: _Case, change: str) -> None:
    versions = {"completeness": "meaning-v1"}
    row = _row("new", "Fresh.", "A", metadata={"tags": ["initial"]})
    plan = case.task.datasets.add_samples([row], label_versions=versions)
    assert plan.ok, plan.errors
    if change == "versions":
        versions["completeness"] = "changed"
    else:
        row.metadata["tags"].append("later")
        row.review = "changed"
        row.entity_ids["book_id"] = "changed"
    stored = plan.execute().datasets.get("v2").train[-1]
    assert stored.review == "Fresh."
    assert stored.metadata["tags"] == ["initial"]
    assert stored.entity_ids == {"book_id": "b-new"}
    assert set(stored.inputs()) == {"review", "synopsis"}


def test_diagnosis_freezes_policy_thresholds(case: _Case) -> None:
    support = {("completeness", "A"): 3}
    plan = case.task.diagnose(SampleSetPlan("train", DiagnosticPolicy("p", min_support=support)))
    assert plan.ok, plan.errors
    support.clear()
    report = plan.execute()
    assert [r.suggested_count for r in report.collection_requests] == [2]
    assert case.task.refresh().diagnostics.get(report.sample_sets.ref) == report


def _with_probabilities(probabilities: dict[str, float]) -> tuple[PredictionInput, PredictionInput]:
    first, second = _predictions()
    signal = TargetSignal("task", probabilities=probabilities)
    return replace(first, signals={"completeness": signal}), second


def _budget_case(reuse: bool) -> tuple[Task, _StubModelGateway]:
    # Two improving iterations, each with one parent, one child and two validation scores.
    gateway, transport = _make_gateway(
        ["A", "B"] + ["A", "C", "A", "B"] * 2 + ["A", "B", "C"] * 3,
        ["First revised instruction.", "Second revised instruction."],
    )
    engine = SprintEngine(storage=MemoryTaskStorage(), gateway=gateway)
    classification = _build_task(max_metric_calls=10)
    classification.dataset.test.extend(
        [_plain_row("test-2", "TEST_ONLY two", "B"), _plain_row("test-3", "TEST_ONLY three", "C")]
    )
    task = engine.tasks.create(classification)
    prog = task.programs.create(task.definition.seed_spec_id, MODEL_ID, inference=INFERENCE)
    task = task.refresh()
    if reuse:
        task.evaluate(prog.program_id, split="validation").execute()
        assert len(transport.task_requests) == 2
        transport.task_requests.clear()
        task = task.refresh()
    return task, transport


def test_optimize_freezes_nested_policy_for_diagnosis_and_redelivery() -> None:
    task, transport = _budget_case(False)
    prog_id = _seed_prog(task)
    support = {("completeness", "C"): 4}

    def prepare(thresholds: dict[tuple[str, str], int]):
        return task.optimize(
            prog_id,
            sample_plan=SampleSetPlan("train", DiagnosticPolicy("p", min_support=thresholds)),
            stop_condition=lambda _: True,
        )

    plan = prepare(support)
    assert plan.ok, plan.errors
    support.clear()
    first = plan.execute(control=ExecutionControl("frozen"))
    diag = task.refresh().diagnostics.get(first.sample_sets.ref)
    assert [r.suggested_count for r in diag.collection_requests] == [3]
    retry = prepare({("completeness", "C"): 4}).execute(control=ExecutionControl("frozen"))
    assert retry.run_id == first.run_id
    assert len(transport.task_requests) == 2 and not transport.reflection_requests


@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "reuse"])
@pytest.mark.parametrize("mode", ["search", "run"])
def test_budget_separates_seed_exploration_and_all_post_tests(reuse: bool, mode: str) -> None:
    task, transport = _budget_case(reuse)
    plan = task.optimize(_seed_prog(task), mode=mode, reflection_model_id=REFL_MODEL_ID)
    assert plan.ok, plan.errors
    assert plan.baseline_reuse.reused is reuse
    seed = 0 if reuse else 2
    test_size = 3 if mode == "run" else 0
    budget = plan.budget
    assert budget.validation_size == 2 and budget.max_metric_calls == 10
    assert budget.seed_val_calls == seed
    assert budget.search_budget_calls == 10 - seed
    assert budget.estimated_min_task_calls == seed + test_size
    assert budget.estimated_max_task_calls == 10 + (1 + (10 - seed) // 2) * test_size
    assert plan.estimated_task_calls == budget.estimated_max_task_calls
    assert not transport.task_requests and not transport.reflection_requests


@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "reuse"])
def test_run_charges_seed_once_and_tests_all_three_candidates(reuse: bool) -> None:
    task, transport = _budget_case(reuse)
    snapshots = []

    def stop_at_three(snapshot: Any) -> bool:
        snapshots.append(snapshot)
        return snapshot.candidate_count >= 3

    plan = task.optimize(
        _seed_prog(task),
        mode="run",
        reflection_model_id=REFL_MODEL_ID,
        stop_condition=stop_at_three,
    )
    assert plan.ok, plan.errors
    result = plan.execute()
    seed = 0 if reuse else 2
    scored = seed + 8
    assert snapshots[0].metric_calls == seed
    assert snapshots[0].usage.task_requests == seed
    assert result.search.statistics.metric_calls == scored
    assert len(result.search.candidates) == 3
    assert set(result.evaluation.reports) == {"0", "1", "2"}
    assert all(r.runtime_statistics.task_requests == 3 for r in result.evaluation.reports.values())
    assert len(transport.reflection_requests) == 2
    assert len(transport.task_requests) == result.runtime_statistics.task_requests == scored + 9
    assert ["TEST_ONLY" in str(r.messages) for r in transport.task_requests] == (
        [False] * scored + [True] * 9
    )
    assert all("TEST_ONLY" not in str(r.messages) for r in transport.reflection_requests)
    assert result.runtime_statistics.task_requests <= plan.budget.estimated_max_task_calls


def test_direct_optimize_workflow_rejects_blank_program_id_before_reservation() -> None:
    from sprint.engine.workflows.optimization import optimize as _wf_optimize

    storage = _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway([], [])
    engine = SprintEngine(storage=storage, gateway=gateway)
    task = engine.tasks.create(_build_task())
    storage.commit_attempts.clear()
    put = Mock()
    storage.on_put_object = put

    with pytest.raises(ValueError, match="program_id"):
        _wf_optimize(engine, task.task_id, program_id="   ")
    put.assert_not_called()
    assert storage.commit_attempts == []
    assert task.refresh().revision == task.revision
    assert not transport.task_requests and not transport.reflection_requests
