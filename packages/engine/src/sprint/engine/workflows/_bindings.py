"""Immutable model and revision bindings shared by the persisted run workflows."""

from __future__ import annotations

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


def request_snapshot(
    repo: Repository, run_id: str | None, expected_revision: int | None, mode: str
) -> tuple[Repository, RunRecord | None]:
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
        return Repository(repo._storage, repo.task_id, run.revision), run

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


def committed_result(repo: Repository, run: RunRecord, request_key: str) -> Any:
    """Read the original result only for an identical, successfully committed request."""
    if run.request_key != request_key:
        raise CommitConflictError(
            repo.task_id,
            run.run_id,
            f"Run {run.run_id!r} already exists with different request parameters",
        )
    if run.result_ref != run.run_id or run.run_id not in repo.root["results"]:
        raise StorageCorruptionError(f"Missing committed result for run {run.run_id!r}")
    return repo.get(repo.root["results"][run.run_id])
