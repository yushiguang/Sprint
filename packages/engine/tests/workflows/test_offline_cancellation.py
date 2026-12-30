"""Real Plan cancellation at the offline publication boundary (INV-004, INV-005)."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
from unittest.mock import Mock

import dspy
import pytest
from test_managed import _FaultyStorage, _make_standard_task, _row

from sprint.engine import (
    CommitUnconfirmed,
    ComparisonPlan,
    DatasetMutationPlan,
    DiagnosticPlan,
    DiagnosticPolicy,
    ExecutionCancelled,
    ExecutionControl,
    ModelProfile,
    PredictionInput,
    PredictionStatus,
    ReviewDecision,
    SampleSetPlan,
    SprintEngine,
    Task,
)
from sprint.engine.sample_sets import ReviewOutcome
from sprint.engine.storage import MemoryTaskStorage

COMMIT_ID = "offline-publication"


@dataclass
class OfflineCase:
    storage: _FaultyStorage
    task: Task
    plan: ComparisonPlan | DiagnosticPlan | DatasetMutationPlan

    def assert_unpublished(self) -> None:
        assert self.task.refresh().revision == self.plan.revision
        assert self.storage.commit_attempts == []
        assert self.task.resolve_commit(COMMIT_ID) is None

    def assert_published_once(self) -> None:
        assert self.storage.commit_attempts == [COMMIT_ID]
        assert self.task.resolve_commit(COMMIT_ID) == self.plan.revision + 1
        assert self.task.refresh().revision == self.plan.revision + 1


@pytest.fixture
def local_task() -> tuple[_FaultyStorage, Task]:
    storage = _FaultyStorage(MemoryTaskStorage())
    engine = SprintEngine(storage=storage)
    classification, definition = _make_standard_task(with_rich_policy=False)
    task = engine.tasks.create(
        "offline",
        classification,
        definition=definition,
        model_profile=ModelProfile(profile_id="local", endpoint_id="stub", model="stub"),
    )
    return storage, task


@pytest.fixture(params=["compare", "diagnose", "apply_reviews", "add_samples"])
def offline(request: pytest.FixtureRequest, local_task: tuple[_FaultyStorage, Task]) -> OfflineCase:
    storage, task = local_task
    if request.param == "add_samples":
        plan = task.datasets.add_samples(
            [_row("tr-4", "A new review.", "A", trust="TRUSTED")], commit_id=COMMIT_ID
        )
    elif request.param == "apply_reviews":
        decision = ReviewDecision("tr-1", "completeness", ReviewOutcome.RELABEL, new_label="C")
        plan = task.datasets.apply_reviews([decision], commit_id=COMMIT_ID)
    else:
        predictions = (
            PredictionInput("tr-1", dspy.Prediction(label="C"), PredictionStatus.VALID),
            PredictionInput("tr-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
            PredictionInput("tr-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
        )
        first = task.replay(predictions, split="train", family_id="one").execute()
        task = task.refresh()
        second = task.replay(predictions, split="train", family_id="two").execute()
        task = task.refresh()
        refs = (first.run_id, second.run_id)
        if request.param == "compare":
            plan = task.compare(refs, commit_id=COMMIT_ID)
        else:
            samples = SampleSetPlan(
                split="train",
                policy=DiagnosticPolicy(version="d1", min_sources=2),
                source_refs=refs,
                reference=(first.run_id, first.candidate_id),
            )
            plan = task.diagnose(samples, commit_id=COMMIT_ID)

    assert plan.ok, plan.errors
    storage.commit_attempts.clear()
    return OfflineCase(storage, task, plan)


def test_pre_cancelled_plan_never_stages_or_commits(offline: OfflineCase) -> None:
    put = Mock()
    offline.storage.on_put_object = put
    control = ExecutionControl()
    assert control.request_cancel()
    with pytest.raises(ExecutionCancelled) as caught:
        offline.plan.execute(control=control)
    assert caught.value.run_id == control.run_id
    with pytest.raises(ValueError, match="already bound"):
        offline.plan.execute(control=control)
    put.assert_not_called()
    offline.assert_unpublished()


def _cancel_at_storage_boundary(
    offline: OfflineCase, control: ExecutionControl, *, during_commit: bool
) -> tuple[bool, Future[object]]:
    """Hold the worker inside storage until the caller's cancellation decision is final."""
    entered, release = Event(), Event()

    def pause(*_args: object) -> None:
        entered.set()
        assert release.wait(timeout=10), "worker was not released"

    if during_commit:
        offline.storage.on_commit_root = pause
    else:
        offline.storage.on_put_object = pause

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(offline.plan.execute, control=control)
        try:
            assert entered.wait(timeout=10), "execution never reached the storage boundary"
            accepted = control.request_cancel()
        finally:
            release.set()
    return accepted, future


def test_cancel_during_staging_never_publishes(offline: OfflineCase) -> None:
    control = ExecutionControl()
    accepted, future = _cancel_at_storage_boundary(offline, control, during_commit=False)
    assert accepted
    offline.assert_unpublished()
    with pytest.raises(ExecutionCancelled) as caught:
        future.result()
    assert caught.value.run_id == control.run_id
    with pytest.raises(ValueError, match="already bound"):
        offline.plan.execute(control=control)


def test_cancel_inside_cas_is_too_late(offline: OfflineCase) -> None:
    control = ExecutionControl()
    accepted, future = _cancel_at_storage_boundary(offline, control, during_commit=True)
    future.result()
    offline.assert_published_once()
    assert not accepted
    assert not control.is_cancelled


def test_cancel_after_success_is_too_late(offline: OfflineCase) -> None:
    control = ExecutionControl()
    offline.plan.execute(control=control)
    offline.assert_published_once()
    assert not control.request_cancel()


def test_bound_control_cannot_be_reused_even_for_same_commit(offline: OfflineCase) -> None:
    control = ExecutionControl()
    offline.plan.execute(control=control)
    put = Mock()
    offline.storage.on_put_object = put
    with pytest.raises(ValueError, match="already bound"):
        offline.plan.execute(control=control)
    put.assert_not_called()
    offline.assert_published_once()


def test_staging_failure_closes_control_without_wrapping_error(offline: OfflineCase) -> None:
    control = ExecutionControl()
    error = OSError("staging failed")
    offline.storage.on_put_object = Mock(side_effect=error)
    with pytest.raises(OSError) as caught:
        offline.plan.execute(control=control)
    assert caught.value is error
    offline.assert_unpublished()
    assert not control.request_cancel()


def test_noop_review_closes_control_without_commit(local_task: tuple[_FaultyStorage, Task]) -> None:
    storage, task = local_task
    storage.commit_attempts.clear()
    control = ExecutionControl()
    plan = task.datasets.apply_reviews([])
    assert plan.execute(control=control).revision == task.revision
    assert not storage.commit_attempts
    assert not control.request_cancel()


def test_lost_ack_preserves_commit_unconfirmed_and_blocks_cancel(offline: OfflineCase) -> None:
    control = ExecutionControl()

    def lose_confirmation(*_args: object) -> None:
        offline.storage.fail_find_commit = True

    offline.storage.on_commit_root = lose_confirmation
    offline.storage.drop_commit_ids.add(COMMIT_ID)
    with pytest.raises(CommitUnconfirmed) as caught:
        offline.plan.execute(control=control)
    assert caught.value.task_id == offline.task.task_id
    assert caught.value.commit_id == COMMIT_ID
    assert caught.value.run_id == control.run_id
    offline.storage.fail_find_commit = False
    offline.assert_published_once()
    assert not control.request_cancel()
