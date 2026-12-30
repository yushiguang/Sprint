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
    ExecutionFailed,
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
from sprint.engine.results import EvaluationResult, OptimizationResult
from sprint.engine.storage import CommitConflictError, MemoryTaskStorage, StorageCorruptionError
from sprint.engine.workflows._bindings import MODEL_CATALOG_TASK_ID
from sprint.engine.workflows.evaluation import replay_predictions
from sprint.engine.workflows.optimization import optimize

TASK = ModelProfile("task", "task-ep", "task-model")
REFLECTION = ModelProfile("reflect", "refl-ep", "reflection-model")


def _create(
    *, program_id: str = "prog-seed",
) -> tuple[SprintEngine, _FaultyStorage, Task, _ScriptedTransport]:
    gateway, transport = _make_gateway(["A", "B", "A", "C", "A", "B"] * 3, ["revise"] * 5)
    storage = _FaultyStorage(MemoryTaskStorage())
    engine = SprintEngine(storage=storage, gateway=gateway)
    task = engine.tasks.create(
        "binding", _build_task(max_metric_calls=6), model_profile=TASK, program_id=program_id
    )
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


@pytest.mark.parametrize("source", ["evaluate", "search"])
def test_explicit_replay_profile_cannot_invent_a_local_candidate(source: str) -> None:
    engine, storage, task, transport = _create()
    if source == "evaluate":
        task.evaluate("prog-seed", split="train").execute(control=ExecutionControl("local"))
    else:
        task.optimize(reflection_profile=REFLECTION, stop_condition=lambda _: True).execute(
            control=ExecutionControl("local")
        )
    task = task.refresh()
    predictions = (replace(_rows()[0], sample_id="tr-1"),)
    candidate = ("local", "42")
    calls = len(transport.task_requests)
    storage.commit_attempts.clear()
    put = Mock()
    storage.on_put_object = put
    plan = task.replay(predictions, split="train", candidate_ref=candidate, model_profile=TASK)
    assert not plan.ok
    control = ExecutionControl("invalid-candidate")
    with pytest.raises(ValueError, match="candidate_ref"):
        replay_predictions(
            engine, task.task_id, split="train", predictions=predictions,
            candidate_ref=candidate, model_profile=TASK, control=control,
        )
    put.assert_not_called()
    assert not control.request_cancel()
    assert not storage.commit_attempts and len(transport.task_requests) == calls
    assert not transport.reflection_requests
    assert "invalid-candidate" not in Repository(storage, task.task_id).root["runs"]


def test_external_candidate_still_accepts_an_explicit_replay_profile() -> None:
    _, _, task, transport = _create()
    plan = task.replay(
        _rows(), split="validation", candidate_ref=("external", "42"), model_profile=TASK
    )
    report = plan.execute(control=ExecutionControl("external-replay"))
    assert (report.search_run_id, report.candidate_id) == ("external", "42")
    assert not transport.task_requests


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


@pytest.mark.parametrize("operation", ["evaluate", "run"])
def test_only_new_runs_bind_and_execute_on_the_selected_gateway(operation: str) -> None:
    engine, storage, task, original = _create()
    gateway, selected = _make_gateway(["A", "B", "A"], [])
    bound = SprintEngine(storage=storage, gateway=gateway)
    if operation == "evaluate":
        plan = task.evaluate("prog-seed", split="validation")
        profiles = (TASK,)
    else:
        plan = task.optimize(mode="run", reflection_profile=REFLECTION, stop_condition=lambda _: True)
        profiles = (TASK, REFLECTION)
    assert plan.ok
    with patch.object(engine, "_for_run", return_value=bound) as bind:
        plan.execute(control=ExecutionControl("gateway"))
        storage.commit_attempts.clear()
        plan.execute(control=ExecutionControl("gateway"))
        bind.assert_called_once_with(*profiles)
    assert not original.task_requests and not original.reflection_requests
    assert len(selected.task_requests) == (2 if operation == "evaluate" else 3)
    assert not storage.commit_attempts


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
    conflict = ExecutionControl("runtime")
    with pytest.raises(CommitConflictError):
        prepare().execute(control=conflict)
    assert not conflict.request_cancel()
    assert len(transport.task_requests) == calls and not storage.commit_attempts


@pytest.mark.parametrize("operation", ["evaluate", "replay"])
@pytest.mark.parametrize("section", ["records", "results"])
def test_report_redelivery_uses_finish_snapshot(operation: str, section: str) -> None:
    _, storage, task, transport = _create()
    plan = (
        task.evaluate("prog-seed", split="validation")
        if operation == "evaluate"
        else task.replay(_rows(), split="validation")
    )
    original = plan.execute(control=ExecutionControl("report"))
    calls = len(transport.task_requests)
    repo = Repository(storage, task.task_id)
    if section == "records":
        first, second = original.records
        repo.root["records"]["report:0"] = repo.put((replace(first, rationale="changed"), second))
    else:
        repo.root["results"]["report"] = repo.put(replace(original, records=None, mean_score=0.1))
    rebound = repo.commit(repo.revision, commit_id="rebind-report")
    storage.commit_attempts.clear()
    put = Mock()
    storage.on_put_object = put
    # A later root with the same successful RunRecord is not a finish transition.
    with (
        patch.object(storage, "find_commit", return_value=rebound) as lookup,
        pytest.raises(StorageCorruptionError),
    ):
        plan.execute(control=ExecutionControl("report"))
    lookup.assert_called_once_with(task.task_id, "finish:report")
    # The genuine finish remains valid even if newer aliases disagree.
    retry = plan.execute(control=ExecutionControl("report"))
    assert retry == original
    put.assert_not_called()
    assert not storage.commit_attempts and len(transport.task_requests) == calls


def test_redelivery_rejects_forged_finish_after_failed_post_test() -> None:
    engine, storage, task, transport = _create()
    engine.runtime = RuntimeConfig(capture_search_predictions=True)
    plan = task.optimize(mode="run", reflection_profile=REFLECTION, stop_condition=lambda _: True)
    with (
        patch.object(SprintEngine, "_evaluate", side_effect=RuntimeError("post-test failed")),
        pytest.raises(ExecutionFailed, match="post-test failed"),
    ):
        plan.execute(control=ExecutionControl("s"))
    repo = Repository(storage, task.task_id)
    failed = repo.get(repo.root["runs"]["s"])
    assert failed.status == "FAILED" and failed.partial.search is not None
    assert storage.find_commit(task.task_id, "seal-search:s") is not None
    assert storage.find_commit(task.task_id, "finish:s") is None
    repo.root["runs"]["s"] = repo.put(
        replace(
            failed, status="SUCCEEDED", phase="SUCCEEDED", result_ref="s", partial=None, error=None
        )
    )
    repo.root["results"]["s"] = repo.put(
        OptimizationResult(
            failed.partial.search, EvaluationResult({}, {}), failed.partial.runtime_statistics
        )
    )
    repo.commit(repo.revision, commit_id="finish:s")
    storage.commit_attempts.clear()
    put = Mock()
    storage.on_put_object = put
    with pytest.raises(StorageCorruptionError):
        plan.execute(control=ExecutionControl("s"))
    put.assert_not_called()
    assert not storage.commit_attempts
    assert len(transport.task_requests) == 2 and not transport.reflection_requests


@pytest.mark.parametrize("mode", ["search", "run"])
def test_search_redelivery_hydrates_only_from_finish_snapshot(mode: str) -> None:
    engine, storage, task, transport = _create()
    engine.runtime = RuntimeConfig(capture_search_predictions=True)
    plan = task.optimize(mode=mode, reflection_profile=REFLECTION, stop_condition=lambda _: True)
    original = plan.execute(control=ExecutionControl("s"))
    search = original if mode == "search" else original.search
    calls = len(transport.task_requests)
    repo = Repository(storage, task.task_id)
    rows = search.validation_records["0"]
    assert len(rows) == 2 and rows[0].score == rows[1].score
    repo.root["validation_records"]["s:0"] = repo.put(rows[::-1])
    if mode == "run":
        (row,) = original.evaluation.reports["0"].records
        repo.root["records"]["s:0"] = repo.put((replace(row, rationale="changed"),))
    repo.commit(repo.revision, commit_id="rebind-search")
    storage.commit_attempts.clear()
    with patch("sprint.engine.workflows.optimization.resolve_baseline_validation") as resolver:
        retry = plan.execute(control=ExecutionControl("s"))
        resolver.assert_not_called()
    retried_search = retry if mode == "search" else retry.search
    assert retried_search.validation_records == search.validation_records
    if mode == "run":
        assert retry.evaluation.reports == original.evaluation.reports
    assert len(transport.task_requests) == calls and not transport.reflection_requests
    assert not storage.commit_attempts


@pytest.mark.parametrize("problem", ["missing", "reserve", "identity"])
def test_redelivery_requires_a_matching_finish_commit(problem: str) -> None:
    _, storage, task, transport = _create()
    plan = task.replay(_rows(), split="validation")
    plan.execute(control=ExecutionControl("report"))
    repo = Repository(storage, task.task_id)
    finish = storage.find_commit(task.task_id, "finish:report")
    if problem == "identity":
        run = repo.get(repo.root["runs"]["report"])
        repo.root["runs"]["report"] = repo.put(replace(run, dataset_version="different"))
        repo.commit(repo.revision, commit_id="rebind-run")
    elif problem == "reserve":
        finish -= 1
    else:
        finish = None
    storage.commit_attempts.clear()
    with (
        patch.object(storage, "find_commit", return_value=finish),
        pytest.raises(StorageCorruptionError),
    ):
        plan.execute(control=ExecutionControl("report"))
    assert not storage.commit_attempts and not transport.task_requests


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
    control = ExecutionControl("future")
    with pytest.raises(CommitConflictError) as error:
        plan.execute(control=control)
    assert error.value.identifier == key
    put.assert_not_called()
    assert not storage.commit_attempts and not transport.task_requests
    assert not control.request_cancel()
    assert "future" not in Repository(storage, task.task_id).root["runs"]


@pytest.mark.parametrize("mode", ["search", "run"])
def test_rejected_search_key_closes_control_without_publishing_failure(mode: str) -> None:
    _, storage, task, transport = _create(program_id="prog:future:1")
    plan = task.optimize(mode=mode, reflection_profile=REFLECTION)
    assert plan.ok
    put = Mock()
    storage.on_put_object = put
    control = ExecutionControl("future")
    with pytest.raises(CommitConflictError) as error:
        plan.execute(control=control)
    assert error.value.identifier == "prog:future:1"
    put.assert_not_called()
    assert not storage.commit_attempts and not Repository(storage, task.task_id).root["runs"]
    assert not transport.task_requests and not transport.reflection_requests
    assert not control.request_stop_search()
    assert not control.request_cancel()
    with pytest.raises(ValueError, match="already bound"):
        plan.execute(control=control)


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
    control = ExecutionControl("unreadable")
    with _unavailable_once(storage, key), pytest.raises(ValueError, match="replan") as error:
        plan.execute(control=control)
    assert isinstance(error.value.__cause__, TimeoutError)
    put.assert_not_called()
    assert not storage.commit_attempts
    assert len(transport.task_requests) == 4 and not transport.reflection_requests
    assert "unreadable" not in Repository(storage, task.task_id).root["runs"]
    assert not control.request_stop_search()
    assert not control.request_cancel()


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
        conflict = ExecutionControl("opt")
        with pytest.raises(CommitConflictError):
            other.execute(control=conflict)
        assert not conflict.request_stop_search()
        assert not conflict.request_cancel()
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
