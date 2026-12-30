"""Immutable model and revision bindings shared by the persisted run workflows."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypedDict

from .._contracts import ModelProfile, RuntimeConfig
from .._persistence import Repository
from ..storage import (
    CommitConflictError,
    RevisionConflictError,
    StorageCorruptionError,
    TaskNotFoundError,
)
from ..tasks import RunRecord

MODEL_CATALOG_TASK_ID = "__sprint_models__"


class _RuntimeArgs(TypedDict, total=False):
    runtime: RuntimeConfig


def runtime_args(pinned_runtime: RuntimeConfig | None) -> _RuntimeArgs:
    """Only Plan-backed calls require the new runtime override on the context factory."""
    return {} if pinned_runtime is None else {"runtime": pinned_runtime}


@contextmanager
def before_reservation(context: Any) -> Iterator[None]:
    """Close a rejected local execution without wrapping errors or publishing a failed run."""
    try:
        yield
    except Exception as exc:
        context.fail(exc)
        raise


def validate_profile_binding(repo: Repository, profile: ModelProfile) -> None:
    """Check both namespaces before staging a user-supplied declarative profile."""
    if not isinstance(profile, ModelProfile):
        raise TypeError("Expected a ModelProfile")
    for source in (repo, Repository(repo._storage, MODEL_CATALOG_TASK_ID)):
        ref = source.root.get("models", {}).get(profile.profile_id)
        if ref is not None and source.get(ref) != profile:
            raise CommitConflictError(
                source.task_id,
                profile.profile_id,
                f"ModelProfile {profile.profile_id!r} already exists with different configuration",
            )


@dataclass(frozen=True)
class CommittedRun:
    """The immutable finish root is the only source for redelivery, including hydration."""

    finish: Repository
    run: RunRecord

    def result(self, request_key: str) -> Any:
        run_id = self.run.run_id
        if self.run.request_key != request_key:
            raise CommitConflictError(
                self.finish.task_id,
                run_id,
                f"Run {run_id!r} already exists with different request parameters",
            )
        if self.run.result_ref != run_id or run_id not in self.finish.root["results"]:
            raise StorageCorruptionError(f"Missing committed result for run {run_id!r}")
        return self.finish.get(self.finish.root["results"][run_id])


def request_snapshot(
    repo: Repository, run_id: str | None, expected_revision: int | None, mode: str
) -> tuple[Repository, CommittedRun | None]:
    """Resolve redelivery before consulting the current definition, active run or gateway."""
    if not repo.revision:
        raise TaskNotFoundError(repo.task_id)
    if expected_revision is not None and (
        type(expected_revision) is not int or expected_revision < 1
    ):
        raise ValueError("expected_revision must be a positive integer or None")
    if run_id is not None and run_id in repo.root["runs"]:
        run = repo.get(repo.root["runs"][run_id])
        if (
            not isinstance(run, RunRecord)
            or run.run_id != run_id
            or type(run.revision) is not int
            or not 0 < run.revision < repo.revision
        ):
            raise StorageCorruptionError(f"Invalid original revision or identity for {run_id!r}")
        if expected_revision is not None and expected_revision != run.revision:
            raise CommitConflictError(
                repo.task_id,
                run_id,
                f"Run {run_id!r} was registered at revision {run.revision}, not {expected_revision}",
            )
        if run.mode != mode or run.status != "SUCCEEDED":
            raise CommitConflictError(
                repo.task_id,
                run_id,
                f"Run {run_id!r} already exists with mode {run.mode!r} and status {run.status!r}",
            )
        revision = repo._storage.find_commit(repo.task_id, f"finish:{run_id}")
        if type(revision) is not int or not run.revision < revision <= repo.revision:
            raise StorageCorruptionError(f"Missing or invalid finish revision for {run_id!r}")
        finish = Repository(repo._storage, repo.task_id, revision)
        # The immutable RunRecord ref binds the complete identity, including request_key.
        if finish.root["runs"].get(run_id) != repo.root["runs"][run_id]:
            raise StorageCorruptionError(f"Run {run_id!r} disagrees with its finish commit")
        start = Repository(repo._storage, repo.task_id, run.revision)
        return start, CommittedRun(finish, run)

    if expected_revision is not None and repo.revision != expected_revision:
        raise RevisionConflictError(repo.task_id, expected_revision, repo.revision)
    if repo.root["active"] is not None:
        raise RevisionConflictError(
            repo.task_id,
            repo.revision,
            repo.revision,
            f"Task {repo.task_id!r} has active run {repo.root['active']!r}",
        )
    return repo, None
