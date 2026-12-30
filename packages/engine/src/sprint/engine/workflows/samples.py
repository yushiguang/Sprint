"""Persisted samples workflows. Public signatures and wire types stay in _managed."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import dspy

from .._contracts import Dataset
from .._managed import (
    ManagedTasks,
    TaskDefinition,
    _deterministic_ref,
    _next_dataset_version,
    _require_nonblank,
    _update_contrast_library_for_next_train,
)
from .._persistence import Repository
from .._runtime import ExecutionContext
from ..data import validate_dataset
from ..diagnostics import DiagnosticPolicy, DiagnosticReport, EvidenceSource, diagnose_dataset
from ..evidence import SearchEvidence
from ..sample_sets import (
    ReviewDecision,
    SampleSetPlan,
    SampleSetResult,
    _clone_example,
    prepare_next_snapshot,
)
from ..storage import (
    CommitConflictError,
    ObjectNotFoundError,
    StorageCorruptionError,
)
from ..tasks import Task
from . import validation
from ._preparation import validate_publication
from ._publication import publish, stage


def _prepare_diagnosis(
    engine: ManagedTasks,
    repo: Repository,
    *,
    plan: SampleSetPlan,
    dataset_version: str | None,
    ref: str | None,
    commit_id: str | None,
) -> tuple[DiagnosticReport, str, str]:
    if not isinstance(plan, SampleSetPlan):
        raise TypeError(f"plan must be a SampleSetPlan, got {type(plan).__name__}")
    if not isinstance(plan.policy, DiagnosticPolicy):
        raise TypeError("plan.policy must be a DiagnosticPolicy")
    if dataset_version is not None:
        _require_nonblank("dataset_version", dataset_version)
    if ref is not None:
        _require_nonblank("ref", ref)
    task_def, dataset = engine._snapshot(repo, dataset_version)
    effective_ds_ver = dataset_version or task_def.current_dataset_version
    eval_ds = dataset.partition(plan.split)

    sources: tuple[EvidenceSource | SearchEvidence, ...]
    if plan.split == "validation":
        sources = validation.search_evidence(repo, plan.source_refs, effective_ds_ver)
    else:
        sources = engine._build_evidence_sources(repo, plan, dataset_version=effective_ds_ver)
    raw_diag = diagnose_dataset(
        dataset=eval_ds,
        targets=task_def.targets,
        policy=plan.policy,
        sources=sources,
        contrast_library=task_def.contrast_library,
        reference=plan.reference,
    )

    pub_ref = ref or _deterministic_ref(
        "ss",
        effective_ds_ver,
        plan.split,
        plan.policy.version,
        raw_diag.source_refs,
        raw_diag.reference,
    )
    published_sample_set = dataclasses.replace(raw_diag.sample_sets, ref=pub_ref)
    published_diag = dataclasses.replace(raw_diag, sample_sets=published_sample_set)
    effective_commit_id = (
        _require_nonblank("commit_id", commit_id)
        if commit_id is not None
        else f"diagnose:{pub_ref}:{repo.revision}"
    )
    if (pub_ref in repo.root["samples"]) != (pub_ref in repo.root["diagnostics"]):
        raise CommitConflictError(repo.task_id, pub_ref, "Incomplete sample set publication")
    validate_publication(
        engine._require_storage(),
        repo,
        effective_commit_id,
        (("samples", pub_ref, published_sample_set), ("diagnostics", pub_ref, published_diag)),
    )
    return published_diag, pub_ref, effective_commit_id


def diagnose(
    engine: ManagedTasks,
    task_id: str,
    *,
    plan: SampleSetPlan,
    dataset_version: str | None = None,
    expected_revision: int | None = None,
    ref: str | None = None,
    commit_id: str | None = None,
    context: ExecutionContext | None = None,
) -> DiagnosticReport:
    """Run offline diagnostics over persisted development reports and publish sample sets."""
    _require_nonblank("task_id", task_id)
    repo, locked_revision = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    published_diag, pub_ref, effective_commit_id = _prepare_diagnosis(
        engine,
        repo,
        plan=plan,
        dataset_version=dataset_version,
        ref=ref,
        commit_id=commit_id,
    )
    if pub_ref in repo.root["diagnostics"]:
        return published_diag
    repo.root["samples"][pub_ref] = stage(context, repo, published_diag.sample_sets)
    repo.root["diagnostics"][pub_ref] = stage(context, repo, published_diag)
    publish(context, repo, locked_revision, effective_commit_id)
    return published_diag


@dataclasses.dataclass(frozen=True)
class _DatasetUpdate:
    definition: TaskDefinition
    dataset: Dataset
    commit_id: str

    def publish(
        self, engine: ManagedTasks, repo: Repository, context: ExecutionContext | None
    ) -> Task:
        version = self.definition.current_dataset_version
        repo.root["datasets"][version] = stage(context, repo, self.dataset)
        repo.root["definition"] = stage(context, repo, self.definition)
        publish(context, repo, repo.revision, self.commit_id)
        return repo.view()._bind_engine(engine)


def _prepare_update(
    engine: ManagedTasks,
    repo: Repository,
    definition: TaskDefinition,
    dataset: Dataset,
    commit_id: str,
) -> _DatasetUpdate:
    version = definition.current_dataset_version
    if version in repo.root["datasets"]:
        raise CommitConflictError(
            repo.task_id,
            version,
            f"Dataset version {version!r} already exists in task {repo.task_id!r}",
        )
    spec = definition.spec_definition
    validate_dataset(
        dataset,
        definition.targets,
        require_test=False,
        input_specs=spec.spec.inputs if spec and spec.spec else None,
        contrast_library=definition.contrast_library,
        objectives=definition.evaluation.objectives,
        feature_version=definition.feature_version,
    )
    validate_publication(
        engine._require_storage(),
        repo,
        commit_id,
        (("datasets", version, dataset),),
        definition=definition,
    )
    return _DatasetUpdate(definition, dataset, commit_id)


def _prepare_reviews(
    engine: ManagedTasks,
    repo: Repository,
    *,
    sample_set_ref: str | None = None,
    decisions: Sequence[ReviewDecision],
    new_version: str | None = None,
    commit_id: str | None = None,
) -> _DatasetUpdate | None:
    task_id = repo.task_id
    if sample_set_ref is not None:
        _require_nonblank("sample_set_ref", sample_set_ref)
    if new_version is not None:
        _require_nonblank("new_version", new_version)

    if commit_id is not None:
        _require_nonblank("commit_id", commit_id)
    task_def, current_dataset = engine._snapshot(repo, None)
    current_ver = task_def.current_dataset_version

    sample_set: SampleSetResult | None = None
    if sample_set_ref is not None:
        ss_ref = repo.root["samples"].get(sample_set_ref)
        if ss_ref is None:
            raise ObjectNotFoundError(task_id, f"samples:{sample_set_ref}")
        sample_set = repo.get(ss_ref)
        if not isinstance(sample_set, SampleSetResult):
            raise StorageCorruptionError(
                f"Sample set {sample_set_ref!r} decoded to {type(sample_set).__name__}"
            )
        if sample_set.ref != sample_set_ref:
            raise StorageCorruptionError(f"Sample set identity mismatch for {sample_set_ref!r}")
        if sample_set.split == "validation":
            raise ValueError("Search validation samples cannot be used for train reviews")
        if sample_set.snapshot_ref != current_ver:
            raise ValueError(
                f"Sample set {sample_set_ref!r} belongs to snapshot {sample_set.snapshot_ref!r}, "
                f"which does not match current dataset version {current_ver!r}"
            )

    candidate_version = (
        new_version
        if new_version is not None
        else _next_dataset_version(current_ver, repo.root["datasets"].keys())
    )
    if candidate_version in repo.root["datasets"] and candidate_version != current_ver:
        raise CommitConflictError(
            task_id,
            candidate_version,
            f"Dataset version {candidate_version!r} already exists in task {task_id!r}",
        )

    next_dataset = prepare_next_snapshot(
        current_dataset,
        task_def.targets,
        sample_set,
        decisions,
        version=candidate_version,
    )

    # Reuse existing snapshot when no decision or membership change occurred.
    if (
        not decisions
        and next_dataset.train == current_dataset.train
        and next_dataset.validation == current_dataset.validation
        and next_dataset.test == current_dataset.test
    ):
        if commit_id is not None and engine._require_storage().find_commit(task_id, commit_id):
            raise CommitConflictError(task_id, commit_id, "Commit ID already used for a mutation")
        return None

    next_library = _update_contrast_library_for_next_train(
        task_def.contrast_library, next_dataset.train, candidate_version
    )
    updated_def = dataclasses.replace(
        task_def,
        current_dataset_version=candidate_version,
        contrast_library=next_library,
    )
    return _prepare_update(
        engine,
        repo,
        updated_def,
        next_dataset,
        commit_id or f"apply-reviews:{candidate_version}:{repo.revision}",
    )


def apply_reviews(
    engine: ManagedTasks,
    task_id: str,
    *,
    sample_set_ref: str | None = None,
    decisions: Sequence[ReviewDecision],
    expected_revision: int | None = None,
    new_version: str | None = None,
    commit_id: str | None = None,
    context: ExecutionContext | None = None,
) -> Task:
    """Apply human review decisions, isolate pending rows/groups, and commit a new snapshot."""
    _require_nonblank("task_id", task_id)
    repo, _ = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    update = _prepare_reviews(
        engine,
        repo,
        sample_set_ref=sample_set_ref,
        decisions=decisions,
        new_version=new_version,
        commit_id=commit_id,
    )
    if update is None:
        return repo.view()._bind_engine(engine)
    return update.publish(engine, repo, context)


def _prepare_additions(
    engine: ManagedTasks,
    repo: Repository,
    *,
    examples: Sequence[dspy.Example],
    split: str = "train",
    new_version: str | None = None,
    label_versions: Mapping[str, str] | None = None,
    commit_id: str | None = None,
) -> _DatasetUpdate:
    if split not in ("train", "validation"):
        raise ValueError(
            f"add_samples only accepts development splits ('train', 'validation'), got {split!r}"
        )
    if not examples or not all(isinstance(ex, dspy.Example) for ex in examples):
        raise ValueError("examples must be a non-empty sequence of dspy.Example")
    if new_version is not None:
        _require_nonblank("new_version", new_version)

    if commit_id is not None:
        _require_nonblank("commit_id", commit_id)
    task_def, current_dataset = engine._snapshot(repo, None)

    expected_label_versions = task_def.label_versions
    if (
        label_versions is not None
        and expected_label_versions
        and dict(label_versions) != dict(expected_label_versions)
    ):
        raise ValueError(
            f"label_versions {dict(label_versions)!r} does not match task definition "
            f"label_versions {dict(expected_label_versions)!r}"
        )

    cloned_new: list[dspy.Example] = []
    for ex in examples:
        meta = ex.get("metadata")
        if isinstance(meta, Mapping) and "label_versions" in meta and expected_label_versions:
            ex_lv = meta["label_versions"]
            if not isinstance(ex_lv, Mapping) or dict(ex_lv) != dict(expected_label_versions):
                raise ValueError(
                    f"Sample {ex.get('sample_id')!r} metadata.label_versions does not match "
                    f"task definition label_versions {dict(expected_label_versions)!r}"
                )
        cloned_new.append(_clone_example(ex))

    current_ver = task_def.current_dataset_version
    candidate_version = (
        new_version
        if new_version is not None
        else _next_dataset_version(current_ver, repo.root["datasets"].keys())
    )
    next_dataset = dataclasses.replace(
        current_dataset,
        train=current_dataset.train + cloned_new if split == "train" else current_dataset.train,
        validation=(
            current_dataset.validation + cloned_new
            if split == "validation"
            else current_dataset.validation
        ),
        version=candidate_version,
    )
    updated_def = dataclasses.replace(task_def, current_dataset_version=candidate_version)
    return _prepare_update(
        engine,
        repo,
        updated_def,
        next_dataset,
        commit_id or f"add-samples:{candidate_version}:{repo.revision}",
    )


def add_samples(
    engine: ManagedTasks,
    task_id: str,
    *,
    examples: Sequence[dspy.Example],
    split: str = "train",
    expected_revision: int | None = None,
    new_version: str | None = None,
    label_versions: Mapping[str, str] | None = None,
    commit_id: str | None = None,
    context: ExecutionContext | None = None,
) -> Task:
    """Append new development samples, validate isolation & label versions, and commit a new snapshot."""
    _require_nonblank("task_id", task_id)
    repo, _ = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    update = _prepare_additions(
        engine,
        repo,
        examples=examples,
        split=split,
        new_version=new_version,
        label_versions=label_versions,
        commit_id=commit_id,
    )
    return update.publish(engine, repo, context)
