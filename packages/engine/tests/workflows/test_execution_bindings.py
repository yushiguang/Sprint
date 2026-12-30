"""Role snapshots, pinned request identity and redelivery (INV-004/008/010/012/013)."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock, patch

import dspy
import pytest
from test_baseline_reuse import _build_task, _make_gateway, _ScriptedTransport
from test_managed import FakeControl, HarnessEngine, _FaultyStorage

from sprint.engine import (
    ExecutionControl,
    ModelProfile,
    PredictionInput,
    PredictionStatus,
    RuntimeConfig,
    SprintEngine,
    TargetSignal,
    Task,
)
from sprint.engine._persistence import Repository
from sprint.engine.storage import CommitConflictError, MemoryTaskStorage
from sprint.engine.workflows.evaluation import replay_predictions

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
        task.task_id, baseline_program_id=program.program_id,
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
        alternate.profile_id, alternate.model_fingerprint,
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


@pytest.mark.parametrize("problem", ["missing", "duplicate", "signal"])
def test_workflow_replay_validates_inputs_before_reserving(problem: str) -> None:
    engine, storage, task, _ = _create()
    first, second = _rows()
    predictions = {
        "missing": (first,),
        "duplicate": (first, second, first),
        "signal": (replace(first, signals={"unknown": TargetSignal("task", confidence=0.1)}), second),
    }[problem]
    put = Mock()
    storage.on_put_object = put
    with pytest.raises(ValueError):
        replay_predictions(engine, task.task_id, split="validation", predictions=predictions)
    put.assert_not_called()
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
    with pytest.raises(CommitConflictError):
        prepare().execute(control=ExecutionControl("runtime"))
    assert len(transport.task_requests) == calls and not storage.commit_attempts
