"""Read-only preparation, request snapshots and sample budgets (INV-001/002/004/008/009/012/013)."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import dspy
import pytest
from test_baseline_reuse import _build_task, _make_gateway, _ScriptedTransport
from test_baseline_reuse import _row as _plain_row
from test_managed import _FaultyStorage, _make_standard_task, _row

from sprint.engine import (
    DiagnosticPolicy,
    ExecutionControl,
    GatewayConfig,
    GEPAConfig,
    ModelProfile,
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
from sprint.engine.sample_sets import ReviewOutcome
from sprint.engine.storage import CommitConflictError, MemoryTaskStorage

PROFILE = ModelProfile(profile_id="task", endpoint_id="task-ep", model="task-model")
REFLECTION = ModelProfile(profile_id="refl", endpoint_id="refl-ep", model="reflection-model")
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
    transport: _ScriptedTransport

    def assert_invalid(self, prepare: Callable[[Task], Any]) -> None:
        task = self.task.refresh()
        put = Mock()
        self.storage.on_put_object = put
        self.storage.commit_attempts.clear()
        plan = prepare(task)
        assert not plan.ok and plan.errors
        with pytest.raises(ValueError):
            plan.execute(control=ExecutionControl("invalid"))
        put.assert_not_called()
        assert self.storage.commit_attempts == []  # includes reserve CAS
        assert task.refresh().revision == task.revision
        assert not self.transport.task_requests and not self.transport.reflection_requests


@pytest.fixture
def case() -> _Case:
    storage = _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway([], [])
    engine = SprintEngine(storage=storage, gateway=gateway)
    classification, definition = _make_standard_task(include_test=False, with_rich_policy=False)
    classification.dataset.train.pop()  # two rows, so a minibatch of three is invalid
    task = engine.tasks.create(
        "prepare", classification, definition=definition, model_profile=PROFILE, commit_id="create"
    )
    return _Case(task, storage, transport)


@pytest.mark.parametrize(
    "prepare",
    [
        pytest.param(lambda t: t.evaluate("", split="validation"), id="blank-evaluation-program"),
        pytest.param(lambda t: t.optimize(""), id="blank-optimization-program"),
        pytest.param(lambda t: t.evaluate("prog-seed", split="train", family_id=" "), id="family"),
        pytest.param(
            lambda t: t.evaluate("prog-seed", split="train", dataset_version=""), id="version"
        ),
        pytest.param(lambda t: t.optimize(optimizer=GEPAConfig(10, 3)), id="minibatch"),
        pytest.param(lambda t: t.optimize(optimizer=GEPAConfig("10", 1)), id="noninteger-budget"),
        pytest.param(lambda t: t.optimize(optimizer=GEPAConfig(10, 1, use_merge=True)), id="merge"),
        pytest.param(lambda t: t.optimize(stop_condition="not callable"), id="stop-condition"),
        pytest.param(lambda t: t.optimize(mode="run"), id="no-test"),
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


def _create_twin(engine: SprintEngine, profile: ModelProfile, *, compare: bool) -> Task:
    task = engine.tasks.create("twin", _build_task(), model_profile=profile)
    if compare:
        for run in ("one", "two"):
            task.replay(_twin_rows(), split="validation").execute(control=ExecutionControl(run))
            task = task.refresh()
    return task


def _twin_rows() -> tuple[PredictionInput, ...]:
    return tuple(replace(row, sample_id=f"val-{i}") for i, row in enumerate(_predictions(), 1))


@pytest.mark.parametrize("switch_at", ["before-plan", "after-plan"])
@pytest.mark.parametrize(
    "action", ["evaluate", "optimize", "replay", "compare", "diagnose", "reviews", "append"]
)
def test_plans_keep_the_task_storage_even_when_revision_and_keys_match(
    action: str, switch_at: str
) -> None:
    first, second = _FaultyStorage(MemoryTaskStorage()), _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway(["A", "B"], [])
    engine = SprintEngine(storage=first, gateway=gateway)
    original = _create_twin(engine, PROFILE, compare=action == "compare")
    other = _create_twin(
        SprintEngine(storage=second),
        replace(PROFILE, model="other-model"),
        compare=action == "compare",
    )
    assert original.revision == other.revision
    second.commit_attempts.clear()
    put = Mock()
    second.on_put_object = put
    if switch_at == "before-plan":
        engine.storage = second
    if action == "evaluate":
        plan = original.evaluate("prog-seed", split="validation")
    elif action == "optimize":
        plan = original.optimize(stop_condition=lambda _: True)
    elif action == "replay":
        plan = original.replay(_twin_rows(), split="validation")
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
    if action in ("evaluate", "optimize"):
        assert [r["model"] for r in transport.task_requests] == [PROFILE.model] * 2
        assert plan.model_profile_digest == PROFILE.model_fingerprint
    else:
        assert not transport.task_requests
    put.assert_not_called()
    assert not second.commit_attempts
    assert original.refresh().revision > original.revision
    assert engine.tasks.get("twin").revision == other.revision
    assert engine.storage is second


def test_old_task_keeps_its_catalog_and_storage_for_program_creation() -> None:
    first, second = MemoryTaskStorage(), MemoryTaskStorage()
    engine = SprintEngine(storage=first)
    original = _create_twin(engine, PROFILE, compare=False)
    alternate = engine.models.register(replace(PROFILE, profile_id="alt", temperature=0.1))
    engine.storage = second
    other = _create_twin(engine, replace(PROFILE, model="other-model"), compare=False)
    engine.models.register(replace(alternate, temperature=0.9))
    new_program = original.refresh().programs.create("spec-seed", "alt")
    assert new_program.model_profile_digest == alternate.model_fingerprint
    assert original.refresh().models.get("alt") == alternate
    assert other.refresh().revision == other.revision


def test_old_task_validation_and_recovery_never_consult_another_storage() -> None:
    storage = MemoryTaskStorage()
    engine = SprintEngine(storage=storage)
    original = _create_twin(engine, PROFILE, compare=False)
    unrelated = MemoryTaskStorage()
    engine.storage = unrelated
    with patch.object(unrelated, "read_root", side_effect=AssertionError("wrong storage")):
        assert original.datasets.validate().ok
        with pytest.raises(ValueError, match="not the active run"):
            original.mark_interrupted("inactive", lease_revoked=True, authorized_by="test")


def test_storage_change_during_catalog_lookup_cannot_redirect_task_creation() -> None:
    first, second = MemoryTaskStorage(), MemoryTaskStorage()
    engine = SprintEngine(storage=first)
    engine.models.register(PROFILE)
    read = first.read_object

    def switch_after_lookup(task_id: str, key: str) -> bytes:
        value = read(task_id, key)
        engine.storage = second
        return value

    with patch.object(first, "read_object", side_effect=switch_after_lookup):
        task = engine.tasks.create("create", _build_task(), model_profile=PROFILE.profile_id)
    assert engine.storage is second
    assert second.read_root("create") is None
    assert SprintEngine(storage=first).tasks.get("create").revision == task.revision


@pytest.mark.parametrize("action", ["task", "program"])
@pytest.mark.parametrize("conflict", [True, False])
def test_creation_checks_catalog_binding_before_first_put(action: str, conflict: bool) -> None:
    storage = _FaultyStorage(MemoryTaskStorage())
    engine = SprintEngine(storage=storage)
    if action == "program":
        original = _create_twin(engine, PROFILE, compare=False)
    engine.models.register(replace(PROFILE, temperature=0.9) if conflict else PROFILE)
    storage.commit_attempts.clear()
    put = Mock()
    storage.on_put_object = put

    def create() -> None:
        if action == "task":
            _create_twin(engine, PROFILE, compare=False)
        else:
            original.programs.create("spec-seed", PROFILE.profile_id, program_id="new")

    if conflict:
        with pytest.raises(CommitConflictError):
            create()
        put.assert_not_called()
        assert not storage.commit_attempts
        if action == "task":
            assert storage.read_root("twin") is None
        else:
            assert original.refresh().revision == original.revision
    else:
        create()
        assert engine.tasks.get("twin").models.get(PROFILE.profile_id) == PROFILE
        assert len(storage.commit_attempts) == 1


def test_creation_rejects_predictor_override_before_first_put() -> None:
    storage = _FaultyStorage(MemoryTaskStorage())
    put = Mock()
    storage.on_put_object = put
    classification = _build_task()
    classification.program.update_config(temperature=0.7)
    with pytest.raises(ValueError, match="Predictor config"):
        SprintEngine(storage=storage).tasks.create("bad", classification, model_profile=PROFILE)
    put.assert_not_called()
    assert not storage.commit_attempts and storage.read_root("bad") is None


@pytest.mark.parametrize("action", ["evaluate", "optimize"])
def test_legacy_managed_predictor_cannot_override_profile(action: str) -> None:
    storage = _FaultyStorage(MemoryTaskStorage())
    gateway, transport = _make_gateway([], [])
    engine = SprintEngine(storage=storage, gateway=gateway)
    classification = _build_task()
    task = engine.tasks.create("override", classification, model_profile=PROFILE)
    # Reconstruct a legacy binding with a real, internally consistent spec and digest.
    classification.program.update_config(temperature=0.7)
    repo = Repository(storage, task.task_id)
    spec = export_spec(classification.program, spec_id="spec-seed", candidate_id="0")
    repo.root["specs"]["spec-seed"] = repo.put(spec)
    repo.root["programs"]["prog-seed"] = repo.put(bind_program("prog-seed", spec, PROFILE))
    repo.commit(task.revision, commit_id="legacy")
    case = _Case(task, storage, transport)
    if action == "evaluate":
        case.assert_invalid(lambda t: t.evaluate("prog-seed", split="validation"))
    else:
        case.assert_invalid(lambda t: t.optimize())


@pytest.mark.parametrize("action", ["evaluate", "run"])
def test_dynamic_route_resolves_once_per_endpoint_before_reserve_and_never_on_retry(
    action: str,
) -> None:
    storage = _FaultyStorage(MemoryTaskStorage())
    config, transport = _make_gateway(
        ["A", "B", "A", "C", "A", "B", "A", "A"], ["Revised instruction."]
    )
    plan_credential = Mock(side_effect=AssertionError("Plan must not retain credentials"))
    credential = Mock(return_value="rotated")
    calls: list[str] = []

    def resolve(endpoint_id: str):
        calls.append(endpoint_id)
        # Any later lookup in an LM worker would silently change the protocol.
        protocol = "openai-chat" if calls.count(endpoint_id) <= 2 else "openai-responses"
        key = plan_credential if calls.count(endpoint_id) == 1 else credential
        return replace(config.endpoints[endpoint_id], protocol=protocol, api_key=key)

    engine = SprintEngine(
        storage=storage, gateway=GatewayConfig(endpoint_resolver=resolve, transport=transport)
    )
    task = engine.tasks.create(
        "route", _build_task(max_metric_calls=6), model_profile=replace(PROFILE, seed=1)
    )
    storage.commit_attempts.clear()
    if action == "evaluate":
        plan = task.evaluate("prog-seed", split="validation")
        endpoints = ["task-ep"]
    else:
        plan = task.optimize(mode="run", reflection_profile=REFLECTION)
        endpoints = ["task-ep", "refl-ep"]
    assert plan.ok, plan.errors
    assert sorted(calls) == sorted(endpoints)
    credential.assert_not_called()
    result = plan.execute(control=ExecutionControl("routed"))
    if action == "run":
        assert len(result.evaluation.reports) == 2
        assert len(transport.task_requests) == 8 and len(transport.reflection_requests) == 1
    else:
        assert len(transport.task_requests) == 2 and not transport.reflection_requests
    count = credential.call_count
    assert count > 0
    storage.commit_attempts.clear()
    plan.execute(control=ExecutionControl("routed"))
    plan_credential.assert_not_called()
    assert credential.call_count == count and not storage.commit_attempts
    assert sorted(calls) == sorted(endpoints * 2)


@pytest.mark.parametrize("action", ["evaluate", "optimize"])
@pytest.mark.parametrize(
    "change", [{"protocol": "openai-responses"}, {"base_url": "https://other.example/v1"}]
)
def test_route_drift_is_rejected_before_reserve_even_when_both_routes_are_capable(
    action: str, change: dict[str, str]
) -> None:
    config, transport = _make_gateway(["A", "B"], [])
    credential = Mock(return_value="unused")
    chat = replace(config.endpoints["task-ep"], api_key=credential)
    resolver = Mock(side_effect=[chat, replace(chat, **change)])
    storage = _FaultyStorage(MemoryTaskStorage())
    engine = SprintEngine(
        storage=storage, gateway=GatewayConfig(endpoint_resolver=resolver, transport=transport)
    )
    task = _create_twin(engine, PROFILE, compare=False)
    plan = (
        task.evaluate("prog-seed", split="validation") if action == "evaluate" else task.optimize()
    )
    assert plan.ok, plan.errors
    assert resolver.call_count == 1  # Both optimizer roles use the same endpoint.
    put = Mock()
    storage.on_put_object = put
    storage.commit_attempts.clear()
    with pytest.raises(ValueError, match="route"):
        plan.execute()
    assert resolver.call_count == 2
    put.assert_not_called()
    credential.assert_not_called()
    assert not storage.commit_attempts and not transport.task_requests


@pytest.mark.parametrize("problem", ["missing", "duplicate", "status", "signal", "label"])
def test_replay_checks_normalized_predictions_before_reserve(case: _Case, problem: str) -> None:
    first, second = _predictions()
    rows = {
        "missing": (first,),
        "duplicate": (first, second, first),
        "status": (replace(first, status=PredictionStatus.INVALID_LABEL), second),
        "signal": (
            replace(first, signals={"unknown": TargetSignal("task", confidence=0.5)}),
            second,
        ),
        "label": (replace(first, prediction=dspy.Prediction(label="unknown")), second),
    }[problem]
    case.assert_invalid(lambda t: t.replay(iter(rows), split="validation"))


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
    validation = case.task.replay(_predictions(), split="validation").execute()
    train_rows = tuple(replace(p, sample_id=f"tr-{i}") for i, p in enumerate(_predictions(), 1))
    train = case.task.refresh().replay(train_rows, split="train").execute()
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
        refs = [
            case.task.refresh().replay(_predictions(), split="validation").execute().run_id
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


@pytest.mark.parametrize("change_at", ["never", "after-planning", "after-reserve"])
def test_replay_freezes_prediction_and_signal_for_result_and_key(
    case: _Case, change_at: str
) -> None:
    original = {"A": 0.7, "B": 0.2, "C": 0.1}
    probabilities = original.copy()
    rows = _with_probabilities(probabilities)
    plan = case.task.replay(iter(rows), split="validation")
    assert plan.ok, plan.errors
    control = ExecutionControl("replay-snapshot")

    def mutate() -> None:
        rows[0].prediction.label = "B"
        probabilities.update(A=0.2, B=0.7)

    if change_at == "after-reserve":
        reserved, resume = Event(), Event()
        commit = case.storage.inner.commit_root

        def pause_after_commit(*args: Any, **kwargs: Any) -> int:
            revision = commit(*args, **kwargs)
            if kwargs["commit_id"].startswith("reserve:"):
                reserved.set()
                assert resume.wait(10), "caller did not release reservation"
            return revision

        with (
            patch.object(case.storage.inner, "commit_root", pause_after_commit),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            future = pool.submit(plan.execute, control=control)
            try:
                assert reserved.wait(10), "worker did not reserve"
                mutate()
            finally:
                resume.set()
            report = future.result(timeout=10)
    else:
        if change_at == "after-planning":
            mutate()
        report = plan.execute(control=control)

    first = report.records[0]
    assert first.predicted == {"completeness": "A"} and report.mean_score == 1.0
    assert first.signals["completeness"].probabilities == original
    assert case.task.refresh().results.get(control.run_id).records().items[0] == first
    # A new request with the original values at the original revision must match the stored key.
    retry = case.task.replay(_with_probabilities(original), split="validation")
    case.storage.commit_attempts.clear()
    assert (
        retry.execute(control=ExecutionControl(control.run_id)).records_digest
        == report.records_digest
    )
    assert not case.storage.commit_attempts and not case.transport.task_requests


def _budget_case(reuse: bool) -> tuple[Task, _ScriptedTransport]:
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
    task = engine.tasks.create("budget", classification, model_profile=PROFILE)
    if reuse:
        task.evaluate("prog-seed", split="validation").execute()
        assert len(transport.task_requests) == 2
        transport.task_requests.clear()
        task = task.refresh()
    return task, transport


def test_optimize_freezes_nested_policy_for_diagnosis_and_redelivery() -> None:
    task, transport = _budget_case(False)
    support = {("completeness", "C"): 4}

    def prepare(thresholds: dict[tuple[str, str], int]):
        return task.optimize(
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
    plan = task.optimize(mode=mode, reflection_profile=REFLECTION)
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

    plan = task.optimize(mode="run", reflection_profile=REFLECTION, stop_condition=stop_at_three)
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
    assert ["TEST_ONLY" in json.dumps(r) for r in transport.task_requests] == (
        [False] * scored + [True] * 9
    )
    assert all("TEST_ONLY" not in json.dumps(r) for r in transport.reflection_requests)
    assert result.runtime_statistics.task_requests <= plan.budget.estimated_max_task_calls
