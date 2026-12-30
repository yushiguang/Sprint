"""Role snapshots, pinned request identity and redelivery (INV-004/008/010/012/013)."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock, patch

import dspy
import pytest
from test_baseline_reuse import _build_task, _make_gateway, _ScriptedTransport
from test_managed import FakeControl, HarnessEngine, SQLiteStorage, _FaultyStorage

from sprint.engine import (
    EndpointConfig,
    ExecutionControl,
    GatewayConfig,
    ModelProfile,
    PredictionInput,
    PredictionStatus,
    RuntimeConfig,
    SprintEngine,
    TargetSignal,
    Task,
)
from sprint.engine._persistence import Repository
from sprint.engine.gateway import ModelGateway
from sprint.engine.storage import CommitConflictError, MemoryTaskStorage
from sprint.engine.workflows._bindings import MODEL_CATALOG_TASK_ID
from sprint.engine.workflows.evaluation import replay_predictions
from sprint.engine.workflows.optimization import optimize

TASK = ModelProfile("task", "task-ep", "task-model")
REFLECTION = ModelProfile("reflect", "refl-ep", "reflection-model")


def _create() -> tuple[SprintEngine, _FaultyStorage, Task, _ScriptedTransport]:
    gateway, transport = _make_gateway(["A", "B", "A", "C", "A", "B"] * 3, ["revise"] * 5)
    storage = _FaultyStorage(MemoryTaskStorage())
    engine = SprintEngine(storage=storage, gateway=gateway)
    task = engine.tasks.create("binding", _build_task(max_metric_calls=6), model_profile=TASK)
    storage.commit_attempts.clear()
    return engine, storage, task, transport


def _rows() -> tuple[PredictionInput, ...]:
    return tuple(
        PredictionInput(
            f"val-{index}", dspy.Prediction(label=label, confidence=0.8), PredictionStatus.VALID
        )
        for index, label in enumerate(("A", "B"), start=1)
    )


def test_replay_default_follows_the_actual_candidate_program_without_a_gateway() -> None:
    engine, storage, task, transport = _create()
    alternate = replace(TASK, profile_id="second", temperature=0.3)
    engine.models.register(alternate)
    program = task.programs.create("spec-seed", alternate.profile_id)
    result = HarnessEngine(storage=storage, task_lm=object()).optimize(
        task.task_id,
        baseline_program_id=program.program_id,
        control=FakeControl(run_id="search:second"),
    )
    calls = len(transport.task_requests)
    offline = SprintEngine(storage=storage).tasks.get(task.task_id)
    candidate = result.run_id, result.optimizer_best_id
    plan = offline.replay(_rows(), split="validation", candidate_ref=candidate)
    first = plan.execute(control=ExecutionControl("candidate-replay"))
    repo = Repository(storage, task.task_id)
    meta = repo.get(repo.root["run_metadata"][first.run_id])
    assert (meta.model_profile_id, meta.model_profile_digest) == (
        alternate.profile_id,
        alternate.model_fingerprint,
    )
    assert first.records[0].signals["completeness"].profile_id == alternate.profile_id
    retry = offline.replay(
        _rows(), split="validation", candidate_ref=candidate, model_profile=alternate
    ).execute(control=ExecutionControl(first.run_id))
    assert retry.records == first.records
    assert len(transport.task_requests) == calls


def test_replay_persists_an_inline_model_and_distinguishes_equal_behavior_ids() -> None:
    _, storage, task, _ = _create()
    offline = SprintEngine(storage=storage).tasks.get(task.task_id)
    supplied = replace(TASK, profile_id="offline")
    plan = offline.replay(_rows(), split="validation", model_profile=supplied)
    report = plan.execute(control=ExecutionControl("inline"))
    reopened = SprintEngine(storage=storage).tasks.get(task.task_id)
    assert reopened.models.get("offline") == supplied
    assert report.records[0].signals["completeness"].profile_id == "offline"
    assert TASK.model_fingerprint == supplied.model_fingerprint
    storage.commit_attempts.clear()
    with pytest.raises(CommitConflictError):
        offline.replay(_rows(), split="validation", model_profile=TASK).execute(
            control=ExecutionControl("inline")
        )
    with pytest.raises(CommitConflictError):
        reopened.replay(_rows(), split="validation", model_profile=supplied).execute(
            control=ExecutionControl("inline")
        )
    assert plan.execute(control=ExecutionControl("inline")).records == report.records
    assert not storage.commit_attempts


@pytest.mark.parametrize("catalog", [True, False])
def test_replay_rejects_conflicting_model_before_writing(catalog: bool) -> None:
    engine, storage, task, _ = _create()
    known = TASK
    if catalog:
        known = engine.models.register(replace(TASK, profile_id="catalog-only"))
    storage.commit_attempts.clear()
    put = Mock()
    storage.on_put_object = put
    conflicting = replace(known, temperature=0.8)
    plan = task.replay(_rows(), split="validation", model_profile=conflicting)
    assert not plan.ok
    with pytest.raises(ValueError):
        plan.execute()
    with pytest.raises(CommitConflictError):
        replay_predictions(
            engine, task.task_id, split="validation", predictions=_rows(), model_profile=conflicting
        )
    put.assert_not_called()
    assert not storage.commit_attempts


@pytest.mark.parametrize("problem", ["missing", "duplicate", "signal", "embedded-status"])
def test_workflow_replay_validates_inputs_before_reserving(problem: str) -> None:
    engine, storage, task, _ = _create()
    first, second = _rows()
    predictions = {
        "missing": (first,),
        "duplicate": (first, second, first),
        "signal": (
            replace(first, signals={"unknown": TargetSignal("task", confidence=0.1)}),
            second,
        ),
        "embedded-status": (
            replace(first, prediction=dspy.Prediction(label="A", output_status="FORMAT_ERROR")),
            second,
        ),
    }[problem]
    put = Mock()
    storage.on_put_object = put
    assert not task.replay(predictions, split="validation").ok
    with pytest.raises(ValueError):
        replay_predictions(engine, task.task_id, split="validation", predictions=predictions)
    put.assert_not_called()
    assert not storage.commit_attempts


def test_default_replay_checks_catalog_once_and_rejects_conflicting_definitions() -> None:
    engine, storage, task, _ = _create()
    with patch.object(storage, "read_root", wraps=storage.read_root) as read:
        assert task.replay(_rows(), split="validation").ok
    assert sum(call.args[0] == MODEL_CATALOG_TASK_ID for call in read.call_args_list) == 1
    engine.models.register(replace(TASK, temperature=0.8))
    assert not task.replay(_rows(), split="validation").ok


@pytest.mark.parametrize("status", list(PredictionStatus))
def test_matching_embedded_replay_status_preserves_invalid_rows(status: PredictionStatus) -> None:
    _, _, task, transport = _create()
    label = "A" if status is PredictionStatus.VALID else None
    row = PredictionInput("val-1", dspy.Prediction(label=label, output_status=status.value), status)
    report = task.replay((row, _rows()[1]), split="validation").execute()
    assert len(report.records) == 2 and report.records[0].status == status
    assert report.mean_score == (1.0 if status is PredictionStatus.VALID else 0.5)
    assert not transport.task_requests


@pytest.mark.parametrize("operation", ["evaluate", "replay"])
def test_runtime_pinned_for_execution_and_redelivery(operation: str) -> None:
    engine, storage, task, transport = _create()

    def prepare():
        if operation == "evaluate":
            return task.evaluate("prog-seed", split="validation")
        return task.replay(_rows(), split="validation")

    original = engine.runtime
    plan = prepare()
    engine.runtime = RuntimeConfig(evaluation_num_threads=2)
    with patch.object(engine, "_evaluate", wraps=engine._evaluate) as evaluate:
        report = plan.execute(control=ExecutionControl("runtime"))
        assert evaluate.call_args.args[3].runtime == original
    calls = len(transport.task_requests)
    storage.commit_attempts.clear()
    assert plan.execute(control=ExecutionControl("runtime")).records == report.records
    with pytest.raises(CommitConflictError):
        prepare().execute(control=ExecutionControl("runtime"))
    assert len(transport.task_requests) == calls and not storage.commit_attempts


@pytest.mark.parametrize("operation", ["evaluate", "replay"])
@pytest.mark.parametrize("section", ["records", "run_metadata", "results"])
def test_existing_evaluation_key_rejected_before_writes(operation: str, section: str) -> None:
    _, storage, task, transport = _create()
    repo = Repository(storage, task.task_id)
    key = "future:0" if section == "records" else "future"
    repo.root.setdefault(section, {})[key] = repo.put(())
    repo.commit(repo.revision, commit_id="preexisting")
    task = task.refresh()
    plan = (
        task.evaluate("prog-seed", split="validation")
        if operation == "evaluate"
        else task.replay(_rows(), split="validation")
    )
    put = Mock()
    storage.on_put_object = put
    storage.commit_attempts.clear()
    with pytest.raises(CommitConflictError):
        plan.execute(control=ExecutionControl("future"))
    put.assert_not_called()
    assert not storage.commit_attempts and not transport.task_requests


@pytest.mark.parametrize("conflict", ["same-endpoint", "same-id"])
def test_reflection_validated_independently_before_reserve(conflict: str) -> None:
    engine, storage, task, transport = _create()
    engine.gateway = ModelGateway(
        GatewayConfig(
            endpoints={
                "task-ep": EndpointConfig(
                    "openai-responses", "https://example.test/v1", api_key="stub"
                )
            },
            transport=transport,
        )
    )
    profile = (
        replace(TASK, profile_id="reflection", seed=2)
        if conflict == "same-endpoint"
        else replace(TASK, model="different")
    )
    put = Mock()
    storage.on_put_object = put
    assert task.optimize().ok
    assert not task.optimize(reflection_profile=profile).ok
    with pytest.raises((ValueError, CommitConflictError)):
        optimize(
            HarnessEngine(storage=storage, gateway=engine.gateway),
            task.task_id,
            reflection_profile=profile,
        )
    put.assert_not_called()
    assert not storage.commit_attempts and not transport.task_requests


def _unavailable_once(storage: _FaultyStorage, ref: str):
    read = storage.read_object
    failed = False

    def sometimes_unavailable(task_id: str, key: str) -> bytes:
        nonlocal failed
        if key == ref and not failed:
            failed = True
            raise TimeoutError("simulated one-shot read failure")
        return read(task_id, key)

    return patch.object(storage, "read_object", side_effect=sometimes_unavailable)


def test_selected_auto_source_cannot_fall_back_when_unreadable_once() -> None:
    _, storage, task, transport = _create()
    for name in ("older", "newer"):
        task.refresh().evaluate("prog-seed", split="validation").execute(
            control=ExecutionControl(name)
        )
    plan = task.refresh().optimize(reflection_profile=REFLECTION)
    assert plan.ok and plan.baseline_reuse.source_ref == "newer"
    key = Repository(storage, task.task_id).root["records"]["newer:0"]
    put = Mock()
    storage.on_put_object = put
    storage.commit_attempts.clear()
    with _unavailable_once(storage, key), pytest.raises(ValueError, match="replan"):
        plan.execute(control=ExecutionControl("unreadable"))
    put.assert_not_called()
    assert not storage.commit_attempts
    assert len(transport.task_requests) == 4 and not transport.reflection_requests


def test_selected_digest_is_checked_before_reserve_and_on_retry() -> None:
    engine, storage, task, transport = _create()
    task.evaluate("prog-seed", split="validation").execute(control=ExecutionControl("base"))
    task = task.refresh()
    plan = task.optimize(
        reflection_profile=REFLECTION, baseline_evaluation="base", stop_condition=lambda _: True
    )
    assert plan.ok and plan.baseline_reuse.records_digest
    changed = replace(plan.baseline_reuse, records_digest="changed")

    def submit_with_wrong_digest() -> None:
        optimize(
            engine,
            task.task_id,
            control=ExecutionControl("bound"),
            expected_revision=task.revision,
            reflection_profile=REFLECTION,
            stop_condition=lambda _: True,
            baseline_evaluation="base",
            pinned_reuse=changed,
        )

    put = Mock()
    storage.on_put_object = put
    storage.commit_attempts.clear()
    with pytest.raises(ValueError, match="replan"):
        submit_with_wrong_digest()
    put.assert_not_called()
    assert not storage.commit_attempts
    plan.execute(control=ExecutionControl("bound"))
    storage.commit_attempts.clear()
    with pytest.raises(CommitConflictError):
        submit_with_wrong_digest()
    assert not storage.commit_attempts and len(transport.task_requests) == 2


@pytest.mark.parametrize("readable", [False, True])
def test_auto_decision_and_roles_survive_reopening_and_redelivery(readable: bool) -> None:
    engine, storage, task, transport = _create()
    task.evaluate("prog-seed", split="validation").execute(control=ExecutionControl("source"))
    task = task.refresh()
    key = Repository(storage, task.task_id).root["records"]["source:0"]
    engine.runtime = RuntimeConfig(capture_search_predictions=True)

    def prepare(profile: ModelProfile = REFLECTION):
        return task.optimize(reflection_profile=profile, stop_condition=lambda _: True)

    reuse = prepare()
    with _unavailable_once(storage, key):
        fresh = prepare()
    assert fresh.ok and not fresh.baseline_reuse.reused and fresh.warnings
    assert reuse.ok and reuse.baseline_reuse.reused
    plan, other = (reuse, fresh) if readable else (fresh, reuse)
    alias = replace(REFLECTION, profile_id="same-behavior")
    alternate = prepare(alias) if readable else None
    engine.runtime = RuntimeConfig()
    result = plan.execute(control=ExecutionControl("opt"))
    assert result.validation_records and result.run_id == "opt"
    expected_calls = 2 if readable else 4
    assert len(transport.task_requests) == expected_calls
    repo = Repository(storage, task.task_id)
    meta = repo.get(repo.root["run_metadata"]["opt"])
    restored = SprintEngine(storage=storage).tasks.get(task.task_id)
    assert restored.models.get(meta.reflection_profile_id) == REFLECTION
    assert meta.reflection_profile_digest == REFLECTION.model_fingerprint
    assert restored.models.get(meta.model_profile_id) == TASK
    assert meta.model_profile_digest == TASK.model_fingerprint
    assert meta.baseline_evaluation_ref == plan.baseline_reuse.source_ref
    assert meta.baseline_records_digest == plan.baseline_reuse.records_digest
    assert meta.validation_records_digests.keys() == result.validation_records.keys()
    restored.replay(_rows(), split="validation").execute()
    storage.commit_attempts.clear()
    with patch("sprint.engine.workflows.optimization.resolve_baseline_validation") as resolver:
        retry = plan.execute(control=ExecutionControl("opt"))
        assert retry.validation_records == result.validation_records
        with pytest.raises(CommitConflictError):
            other.execute(control=ExecutionControl("opt"))
        if alternate is not None:
            with pytest.raises(CommitConflictError):
                alternate.execute(control=ExecutionControl("opt"))
        resolver.assert_not_called()
    assert len(transport.task_requests) == expected_calls
    assert not transport.reflection_requests and not storage.commit_attempts


def test_role_snapshots_resolve_in_a_fresh_process_without_catalog_or_gateway(
    tmp_path: Path,
) -> None:
    database = tmp_path / "roles.db"
    with SQLiteStorage(database) as storage:
        gateway, _ = _make_gateway(["A", "B"], [])
        engine = SprintEngine(storage=storage, gateway=gateway)
        task = engine.tasks.create("roles", _build_task(), model_profile=TASK)
        task.replay(
            _rows(), split="validation", model_profile=replace(TASK, profile_id="offline")
        ).execute(control=ExecutionControl("offline-run"))
        task.refresh().optimize(
            reflection_profile=REFLECTION, stop_condition=lambda _: True
        ).execute(control=ExecutionControl("search"))

    examples = Path(__file__).resolve().parents[2] / "examples"
    check = dedent("""
        import sys
        from sprint.engine import SprintEngine
        from sprint.engine._persistence import Repository
        sys.path.insert(0, sys.argv[1])
        from sqlite_storage import SQLiteStorage

        with SQLiteStorage(sys.argv[2]) as storage:
            task = SprintEngine(storage=storage).tasks.get("roles")
            repo = Repository(storage, task.task_id)
            search = repo.get(repo.root["run_metadata"]["search"])
            replay = repo.get(repo.root["run_metadata"]["offline-run"])
            for expected, profile_id, digest in (
                ("task", search.model_profile_id, search.model_profile_digest),
                ("reflect", search.reflection_profile_id, search.reflection_profile_digest),
                ("offline", replay.model_profile_id, replay.model_profile_digest),
            ):
                assert profile_id == expected
                assert task.models.get(profile_id).model_fingerprint == digest
            assert task.programs.get("prog:search:0").model_profile_id == search.model_profile_id
    """)
    subprocess.run(
        [sys.executable, "-I", "-c", check, str(examples), str(database)],
        check=True,
        cwd=tmp_path,
        timeout=30,
    )
