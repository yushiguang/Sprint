"""Persisted samples workflows. Public signatures and wire types stay in _managed."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import dspy

from .._contracts import Dataset
from .._managed import (
    ManagedTasks,
    _deterministic_ref,
    _next_dataset_version,
    _require_nonblank,
    _update_contrast_library_for_next_train,
)
from .._runtime import ExecutionContext
from ..data import validate_dataset
from ..diagnostics import DiagnosticReport, EvidenceSource, diagnose_dataset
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
from ._publication import publish, stage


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
    if not isinstance(plan, SampleSetPlan):
        raise TypeError(f"plan must be a SampleSetPlan, got {type(plan).__name__}")
    if dataset_version is not None:
        _require_nonblank("dataset_version", dataset_version)
    if ref is not None:
        _require_nonblank("ref", ref)

    repo, locked_revision = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    task_def, dataset = engine._snapshot(repo, dataset_version)
    effective_ds_ver = dataset_version or task_def.current_dataset_version
    eval_ds = dataset.partition(plan.split)

    sources: tuple[EvidenceSource | SearchEvidence, ...]
    if plan.split == "validation":
        sources = validation.search_evidence(repo, plan.source_refs, effective_ds_ver)
    else:
        sources = engine._build_evidence_sources(
            repo, plan, dataset_version=effective_ds_ver
        )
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

    ss_obj_ref = stage(context, repo, published_sample_set)
    diag_obj_ref = stage(context, repo, published_diag)

    existing_ss = repo.root["samples"].get(pub_ref)
    existing_diag = repo.root["diagnostics"].get(pub_ref)
    if existing_ss is not None or existing_diag is not None:
        if existing_ss != ss_obj_ref or existing_diag != diag_obj_ref:
            raise CommitConflictError(
                task_id,
                pub_ref,
                f"Sample set ref {pub_ref!r} already exists with different content",
            )
        # Identical immutable publication already committed -> idempotent return.
        return published_diag

    repo.root["samples"][pub_ref] = ss_obj_ref
    repo.root["diagnostics"][pub_ref] = diag_obj_ref
    effective_commit_id = (
        _require_nonblank("commit_id", commit_id)
        if commit_id is not None
        else f"diagnose:{pub_ref}:{locked_revision}"
    )
    publish(context, repo, locked_revision, effective_commit_id)
    return published_diag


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
    if sample_set_ref is not None:
        _require_nonblank("sample_set_ref", sample_set_ref)
    if new_version is not None:
        _require_nonblank("new_version", new_version)

    repo, locked_revision = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    task_def = engine._load_definition(repo)
    current_ver = task_def.current_dataset_version
    ds_ref = repo.root["datasets"].get(current_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{current_ver}")
    current_dataset: Dataset = repo.get(ds_ref)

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
        return repo.view()._bind_engine(engine)

    next_library = _update_contrast_library_for_next_train(
        task_def.contrast_library, next_dataset.train, candidate_version
    )
    input_specs = (
        task_def.spec_definition.spec.inputs
        if task_def.spec_definition is not None
        and task_def.spec_definition.spec is not None
        else None
    )
    validate_dataset(
        next_dataset,
        task_def.targets,
        require_test=False,
        input_specs=input_specs,
        contrast_library=next_library,
        objectives=task_def.evaluation.objectives,
        feature_version=task_def.feature_version,
    )

    updated_def = dataclasses.replace(
        task_def,
        current_dataset_version=candidate_version,
        contrast_library=next_library,
    )
    repo.root["datasets"][candidate_version] = stage(context, repo, next_dataset)
    repo.root["definition"] = stage(context, repo, updated_def)
    effective_commit_id = (
        _require_nonblank("commit_id", commit_id)
        if commit_id is not None
        else f"apply-reviews:{candidate_version}:{locked_revision}"
    )
    publish(context, repo, locked_revision, effective_commit_id)
    return repo.view()._bind_engine(engine)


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
    if split not in ("train", "validation"):
        raise ValueError(
            f"add_samples only accepts development splits ('train', 'validation'), got {split!r}"
        )
    if not examples or not all(isinstance(ex, dspy.Example) for ex in examples):
        raise ValueError("examples must be a non-empty sequence of dspy.Example")
    if new_version is not None:
        _require_nonblank("new_version", new_version)

    repo, locked_revision = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    task_def = engine._load_definition(repo)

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
    ds_ref = repo.root["datasets"].get(current_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{current_ver}")
    current_dataset: Dataset = repo.get(ds_ref)

    candidate_version = (
        new_version
        if new_version is not None
        else _next_dataset_version(current_ver, repo.root["datasets"].keys())
    )
    if candidate_version in repo.root["datasets"]:
        raise CommitConflictError(
            task_id,
            candidate_version,
            f"Dataset version {candidate_version!r} already exists in task {task_id!r}",
        )

    next_train = [_clone_example(ex) for ex in current_dataset.train]
    next_val = [_clone_example(ex) for ex in current_dataset.validation]
    next_test = (
        [_clone_example(ex) for ex in current_dataset.test]
        if current_dataset.test is not None
        else None
    )
    if split == "train":
        next_train.extend(cloned_new)
    else:
        next_val.extend(cloned_new)

    next_dataset = Dataset(
        train=next_train,
        validation=next_val,
        test=next_test,
        version=candidate_version,
        group_by=current_dataset.group_by,
    )

    input_specs = (
        task_def.spec_definition.spec.inputs
        if task_def.spec_definition is not None
        and task_def.spec_definition.spec is not None
        else None
    )
    validate_dataset(
        next_dataset,
        task_def.targets,
        require_test=False,
        input_specs=input_specs,
        contrast_library=task_def.contrast_library,
        objectives=task_def.evaluation.objectives,
        feature_version=task_def.feature_version,
    )

    updated_def = dataclasses.replace(
        task_def, current_dataset_version=candidate_version
    )
    repo.root["datasets"][candidate_version] = stage(context, repo, next_dataset)
    repo.root["definition"] = stage(context, repo, updated_def)
    effective_commit_id = (
        _require_nonblank("commit_id", commit_id)
        if commit_id is not None
        else f"add-samples:{candidate_version}:{locked_revision}"
    )
    publish(context, repo, locked_revision, effective_commit_id)
    return repo.view()._bind_engine(engine)
