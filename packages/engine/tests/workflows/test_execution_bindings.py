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
from test_baseline_reuse import _build_task, _make_gateway, _StubModelGateway
from test_managed import HarnessEngine, SQLiteStorage, _FaultyStorage

from sprint.engine import (
    ExecutionControl,
    ExecutionFailed,
    InferenceSpec,
    ModelCapabilities,
    NumericRange,
    PredictionInput,
    PredictionStatus,
    RuntimeConfig,
    SprintEngine,
    Task,
)
from sprint.engine._persistence import Repository
from sprint.engine.gateway import compute_model_fingerprint
from sprint.engine.results import EvaluationResult, OptimizationResult
from sprint.engine.storage import CommitConflictError, MemoryTaskStorage, StorageCorruptionError
from sprint.engine.workflows.optimization import optimize

TASK_MODEL_ID = "task-model"
REFLECTION_MODEL_ID = "reflection-model"
TASK_INF = InferenceSpec()
REFLECTION_INF = InferenceSpec()


def _create() -> tuple[SprintEngine, _FaultyStorage, Task, str, _StubModelGateway]:
    gateway, transport = _make_gateway(["A", "B", "A", "C", "A", "B"] * 3, ["revise"] * 5)
    storage = _FaultyStorage(MemoryTaskStorage())
    engine = SprintEngine(storage=storage, gateway=gateway)
    task = engine.tasks.create(_build_task(max_metric_calls=6))
    seed_program = task.programs.create(
        task.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INF
    )
    task = task.refresh()
    storage.commit_attempts.clear()
    return engine, storage, task, seed_program.program_id, transport


def _rows() -> tuple[PredictionInput, ...]:
    return tuple(
        PredictionInput(
            f"val-{index}", dspy.Prediction(label=label, confidence=0.8), PredictionStatus.VALID
        )
        for index, label in enumerate(("A", "B"), start=1)
    )


@pytest.mark.parametrize("operation", ["evaluate", "run"])
def test_only_new_runs_bind_and_execute_on_the_selected_gateway(operation: str) -> None:
    engine, storage, task, program_id, original = _create()
    gateway, selected = _make_gateway(["A", "B", "A"], [])
    engine.gateway = gateway
    if operation == "evaluate":
        plan = task.evaluate(program_id, split="validation")
    else:
        plan = task.optimize(
            program_id,
            mode="run",
            reflection_model_id=REFLECTION_MODEL_ID,
            reflection_inference=REFLECTION_INF,
            stop_condition=lambda _: True,
        )
    assert plan.ok
    with patch.object(engine, "_for_run", wraps=engine._for_run) as bind:
        plan.execute(control=ExecutionControl("gateway"))
        storage.commit_attempts.clear()
        plan.execute(control=ExecutionControl("gateway"))
        bind.assert_called_once()
    assert not original.task_requests and not original.reflection_requests
    assert len(selected.task_requests) == (2 if operation == "evaluate" else 3)
    assert not storage.commit_attempts


@pytest.mark.parametrize("operation", ["evaluate"])
def test_runtime_pinned_for_execution_and_redelivery(operation: str) -> None:
    engine, storage, task, program_id, transport = _create()

    def prepare():
        return task.evaluate(program_id, split="validation")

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


@pytest.mark.parametrize("operation", ["evaluate"])
@pytest.mark.parametrize("section", ["records", "results"])
def test_report_redelivery_uses_finish_snapshot(operation: str, section: str) -> None:
    _, storage, task, program_id, transport = _create()
    plan = task.evaluate(program_id, split="validation")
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
    engine, storage, task, program_id, transport = _create()
    engine.runtime = RuntimeConfig(capture_search_predictions=True)
    plan = task.optimize(
        program_id,
        mode="run",
        reflection_model_id=REFLECTION_MODEL_ID,
        stop_condition=lambda _: True,
    )
    with (
        patch.object(SprintEngine, "_evaluate", side_effect=RuntimeError("post-test failed")),
        pytest.raises(ExecutionFailed, match="post-test failed"),
    ):
        plan.execute(control=ExecutionControl("s"))
    repo = Repository(storage, task.task_id)
    failed = repo.get(repo.root["runs"]["s"])
    hydrated = task.refresh().runs.get("s")
    assert failed.status == "FAILED"
    assert failed.partial.search is None and failed.partial.search_ref is not None
    assert hydrated.partial.search is not None
    assert storage.find_commit(task.task_id, "seal-search:s") is not None
    assert storage.find_commit(task.task_id, "finish:s") is None
    repo.root["runs"]["s"] = repo.put(
        replace(
            failed, status="SUCCEEDED", phase="SUCCEEDED", result_ref="s", partial=None, error=None
        )
    )
    repo.root["results"]["s"] = repo.put(
        OptimizationResult(
            hydrated.partial.search, EvaluationResult({}, {}), hydrated.partial.runtime_statistics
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
    engine, storage, task, program_id, transport = _create()
    engine.runtime = RuntimeConfig(capture_search_predictions=True)
    plan = task.optimize(
        program_id,
        mode=mode,
        reflection_model_id=REFLECTION_MODEL_ID,
        stop_condition=lambda _: True,
    )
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
    _, storage, task, program_id, transport = _create()
    plan = task.evaluate(program_id, split="validation")
    plan.execute(control=ExecutionControl("report"))
    calls = len(transport.task_requests)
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
    assert not storage.commit_attempts and len(transport.task_requests) == calls


@pytest.mark.parametrize("operation", ["evaluate"])
@pytest.mark.parametrize("section", ["records", "run_metadata", "results"])
def test_existing_evaluation_key_rejected_before_writes(operation: str, section: str) -> None:
    _, storage, task, program_id, transport = _create()
    repo = Repository(storage, task.task_id)
    key = "future:0" if section == "records" else "future"
    repo.root.setdefault(section, {})[key] = repo.put(())
    repo.commit(repo.revision, commit_id="preexisting")
    task = task.refresh()
    plan = task.evaluate(program_id, split="validation")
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
    _, storage, task, program_id, transport = _create()
    repo = Repository(storage, task.task_id)
    repo.root["programs"]["prog:future:1"] = repo.root["programs"][program_id]
    repo.commit(repo.revision, commit_id="preexisting")
    task = task.refresh()
    storage.commit_attempts.clear()
    plan = task.optimize(
        program_id,
        mode=mode,
        reflection_model_id=REFLECTION_MODEL_ID,
    )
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


@pytest.mark.parametrize("conflict", ["unknown-model", "out-of-range"])
def test_reflection_validated_independently_before_reserve(conflict: str) -> None:
    engine, storage, task, program_id, transport = _create()
    transport.capabilities[REFLECTION_MODEL_ID] = ModelCapabilities(
        model_id=REFLECTION_MODEL_ID,
        supports_response_schema=True,
        revision="r1",
        param_specs={"temperature": NumericRange(0.0, 1.0)},
    )
    bad_model = "missing-model" if conflict == "unknown-model" else REFLECTION_MODEL_ID
    bad_inf = InferenceSpec() if conflict == "unknown-model" else InferenceSpec(temperature=1.5)
    put = Mock()
    storage.on_put_object = put
    assert task.optimize(program_id).ok
    assert not task.optimize(
        program_id, reflection_model_id=bad_model, reflection_inference=bad_inf
    ).ok
    with pytest.raises((ValueError, KeyError, CommitConflictError)):
        optimize(
            HarnessEngine(storage=storage, gateway=engine.gateway),
            task.task_id,
            program_id=program_id,
            reflection_model_id=bad_model,
            reflection_inference=bad_inf,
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
    _, storage, task, program_id, transport = _create()
    for name in ("older", "newer"):
        task.refresh().evaluate(program_id, split="validation").execute(
            control=ExecutionControl(name)
        )
    plan = task.refresh().optimize(program_id, reflection_model_id=REFLECTION_MODEL_ID)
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
    engine, storage, task, program_id, transport = _create()
    task.evaluate(program_id, split="validation").execute(control=ExecutionControl("base"))
    task = task.refresh()
    plan = task.optimize(
        program_id,
        reflection_model_id=REFLECTION_MODEL_ID,
        baseline_evaluation="base",
        stop_condition=lambda _: True,
    )
    assert plan.ok and plan.baseline_reuse.records_digest
    changed = replace(plan.baseline_reuse, records_digest="changed")

    def submit_with_wrong_digest() -> None:
        optimize(
            engine,
            task.task_id,
            program_id=program_id,
            control=ExecutionControl("bound"),
            expected_revision=task.revision,
            reflection_model_id=REFLECTION_MODEL_ID,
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
    engine, storage, task, program_id, transport = _create()
    task.evaluate(program_id, split="validation").execute(control=ExecutionControl("source"))
    task = task.refresh()
    key = Repository(storage, task.task_id).root["records"]["source:0"]
    engine.runtime = RuntimeConfig(capture_search_predictions=True)

    def prepare(inf: InferenceSpec = REFLECTION_INF):
        return task.optimize(
            program_id,
            reflection_model_id=REFLECTION_MODEL_ID,
            reflection_inference=inf,
            stop_condition=lambda _: True,
        )

    reuse = prepare()
    with _unavailable_once(storage, key):
        fresh = prepare()
    assert fresh.ok and not fresh.baseline_reuse.reused and fresh.warnings
    assert reuse.ok and reuse.baseline_reuse.reused
    plan, other = (reuse, fresh) if readable else (fresh, reuse)
    alternate = prepare(InferenceSpec(temperature=0.7)) if readable else None
    engine.runtime = RuntimeConfig()
    result = plan.execute(control=ExecutionControl("opt"))
    assert result.validation_records and result.run_id == "opt"
    expected_calls = 2 if readable else 4
    assert len(transport.task_requests) == expected_calls
    repo = Repository(storage, task.task_id)
    meta = repo.get(repo.root["run_metadata"]["opt"])
    restored = SprintEngine(storage=storage).tasks.get(task.task_id)
    task_caps = transport.describe(TASK_MODEL_ID)
    refl_caps = transport.describe(REFLECTION_MODEL_ID)
    assert meta.reflection_model_id == REFLECTION_MODEL_ID
    assert meta.reflection_model_fingerprint == compute_model_fingerprint(
        REFLECTION_MODEL_ID, refl_caps, REFLECTION_INF
    )
    assert meta.model_id == TASK_MODEL_ID
    assert meta.model_fingerprint == compute_model_fingerprint(
        TASK_MODEL_ID, task_caps, TASK_INF
    )
    assert restored.programs.get(program_id).model_id == TASK_MODEL_ID
    assert restored.programs.get(program_id).inference == TASK_INF
    assert meta.baseline_evaluation_ref == plan.baseline_reuse.source_ref
    assert meta.baseline_records_digest == plan.baseline_reuse.records_digest
    assert meta.validation_records_digests.keys() == result.validation_records.keys()
    restored.datasets.add_samples(
        [dspy.Example(sample_id="extra", review="extra", label="A").with_inputs("review")]
    ).execute()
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
        task = engine.tasks.create(_build_task())
        task_id = task.task_id
        seed_program = task.programs.create(
            task.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INF
        )
        task.refresh().optimize(
            seed_program.program_id,
            reflection_model_id=REFLECTION_MODEL_ID,
            reflection_inference=REFLECTION_INF,
            stop_condition=lambda _: True,
        ).execute(control=ExecutionControl("search"))

    examples = Path(__file__).resolve().parents[2] / "examples"
    check = dedent("""
        import sys
        from sprint.engine import InferenceSpec, SprintEngine
        from sprint.engine._persistence import Repository
        sys.path.insert(0, sys.argv[1])
        from sqlite_storage import SQLiteStorage

        with SQLiteStorage(sys.argv[2]) as storage:
            task = SprintEngine(storage=storage).tasks.get(sys.argv[3])
            repo = Repository(storage, task.task_id)
            search = repo.get(repo.root["run_metadata"]["search"])
            assert search.model_id == "task-model"
            assert search.reflection_model_id == "reflection-model"
            assert search.model_fingerprint
            assert search.reflection_model_fingerprint
            prog = task.programs.get("prog:search:0")
            assert prog.model_id == search.model_id
            assert prog.inference == InferenceSpec()
    """)
    subprocess.run(
        [sys.executable, "-I", "-c", check, str(examples), str(database), task_id],
        check=True,
        cwd=tmp_path,
        timeout=30,
    )
