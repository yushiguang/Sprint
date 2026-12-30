"""Persisted Schema v2 evaluation, replay, and comparison workflows."""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

from .._contracts import Dataset, ModelProfile
from .._evaluation import SampleEvaluator
from .._managed import (
    DEFAULT_EVIDENCE_FAMILY_ID,
    ComparisonSummary,
    ManagedTasks,
    _compute_request_key,
    _decode_evaluation_policy,
    _deterministic_ref,
    _extract_report_from_run,
    _require_nonblank,
    _RunMetadata,
    _validate_candidate_id,
    _validate_candidate_ref,
)
from .._persistence import Repository
from .._runtime import ExecutionContext
from ..data import validate_evaluation_dataset
from ..metrics import EvaluationComparison, EvaluationReport, compare_reports
from ..results import (
    PredictionInput,
    PredictionRecord,
)
from ..storage import (
    CommitConflictError,
    CommitUnconfirmed,
    ObjectNotFoundError,
    RevisionConflictError,
    StorageCorruptionError,
    TaskNotFoundError,
)
from ..tasks import RunRecord
from ._publication import publish, stage


def evaluate_program(
    engine: ManagedTasks,
    task_id: str,
    *,
    program_id: str,
    split: str,
    dataset_version: str | None = None,
    expected_revision: int | None = None,
    family_id: str | None = None,
    control: Any = None,
) -> EvaluationReport:
    """Restore a persisted Program (ClassificationSpec x ModelProfile), evaluate it, and commit."""
    storage = engine._require_storage()
    _require_nonblank("task_id", task_id)
    _require_nonblank("program_id", program_id)
    _require_nonblank("split", split)
    if dataset_version is not None:
        _require_nonblank("dataset_version", dataset_version)
    resolved_family_id = (
        _require_nonblank("family_id", family_id)
        if family_id is not None
        else DEFAULT_EVIDENCE_FAMILY_ID
    )

    repo = Repository(storage, task_id)
    if repo.revision == 0:
        raise TaskNotFoundError(task_id)

    supplied_run_id = getattr(control, "run_id", None) if control is not None else None
    if supplied_run_id is not None:
        _require_nonblank("context.run_id", supplied_run_id)

    # Idempotent retry check before revision/active/gateway checks.
    if supplied_run_id is not None and supplied_run_id in repo.root["runs"]:
        context = engine._context(control=control, replay=False, mode="evaluate")
        run_id = _require_nonblank("context.run_id", context.run_id)
        engine._check_or_fail(context)
        existing_run: RunRecord = repo.get(repo.root["runs"][run_id])
        if (
            expected_revision is not None
            and existing_run.revision is not None
            and expected_revision != existing_run.revision
        ):
            raise CommitConflictError(
                task_id,
                run_id,
                f"Run {run_id!r} was registered at revision {existing_run.revision}, "
                f"not {expected_revision}",
            )
        start_repo = (
            Repository(storage, task_id, revision=existing_run.revision)
            if existing_run.revision is not None
            else repo
        )
        start_def = engine._load_definition(start_repo)
        eff_ds_ver = dataset_version or start_def.current_dataset_version
        prog, spec, model_profile = engine._load_program_bundle(start_repo, program_id)
        expected_key = _compute_request_key(
            {
                "op": "evaluate",
                "dataset_version": eff_ds_ver,
                "split": split,
                "program_id": program_id,
                "spec_id": spec.spec_id,
                "model_profile_digest": model_profile.model_fingerprint,
                "family_id": resolved_family_id,
            }
        )
        if existing_run.request_key != expected_key:
            raise CommitConflictError(
                task_id,
                run_id,
                f"Run {run_id!r} already exists with different evaluation parameters",
            )
        if existing_run.status != "SUCCEEDED":
            raise CommitConflictError(
                task_id,
                run_id,
                f"Run {run_id!r} already exists with status {existing_run.status!r}; "
                "refusing duplicate evaluation",
            )
        if run_id not in repo.root["results"]:
            raise StorageCorruptionError(
                f"Succeeded evaluation run {run_id!r} is missing its committed result"
            )
        committed_report = repo.get(repo.root["results"][run_id])
        if not isinstance(committed_report, EvaluationReport):
            raise StorageCorruptionError(
                f"Expected EvaluationReport for run {run_id!r}, got {type(committed_report).__name__}"
            )
        hydrated_report = engine._hydrate_report_records(repo, run_id, committed_report)
        engine._prepare_success(context, committed=True)
        context.finish()
        return hydrated_report

    if expected_revision is not None:
        if type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("expected_revision must be a positive integer or None")
        if repo.revision != expected_revision:
            raise RevisionConflictError(task_id, expected_revision, repo.revision)
    locked_revision = repo.revision
    if repo.root["active"] is not None:
        raise RevisionConflictError(
            task_id,
            locked_revision,
            repo.revision,
            f"Task {task_id!r} has active run {repo.root['active']!r}",
        )

    gateway = getattr(engine, "gateway", None)
    if gateway is None:
        raise ValueError("ModelGateway is required for evaluate()")

    task_def = engine._load_definition(repo)
    effective_ds_ver = dataset_version or task_def.current_dataset_version
    ds_ref = repo.root["datasets"].get(effective_ds_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
    dataset: Dataset = repo.get(ds_ref)
    eval_ds = dataset.partition(split)

    prog, spec, model_profile = engine._load_program_bundle(repo, program_id)
    gw_errors = gateway.validate_profile(model_profile)
    if gw_errors:
        raise ValueError("; ".join(gw_errors))

    context = engine._context(
        control=control,
        replay=False,
        mode="evaluate",
        task_profile=model_profile,
    )
    run_id = _require_nonblank("context.run_id", context.run_id)
    context.profile_id = model_profile.profile_id
    engine._check_or_fail(context)
    if split == "test":
        engine._check_holdout(repo, task_def, dataset, spec.search_run_id)
    program = engine._restore_and_verify(spec, task_def)
    evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
    SampleEvaluator(task_def.targets, evaluation_policy)

    input_specs = (
        task_def.spec_definition.spec.inputs
        if task_def.spec_definition is not None
        and task_def.spec_definition.spec is not None
        else None
    )
    validate_evaluation_dataset(
        eval_ds,
        task_def.targets,
        program=program,
        input_specs=input_specs,
        feature_version=task_def.feature_version,
    )

    candidate_ref: tuple[str | None, str] = (
        spec.search_run_id,
        _validate_candidate_id(spec.candidate_id),
    )
    seen_ids = engine._compute_seen_sample_ids(repo, spec, dataset, split)
    request_key = _compute_request_key(
        {
            "op": "evaluate",
            "dataset_version": effective_ds_ver,
            "split": split,
            "program_id": program_id,
            "spec_id": spec.spec_id,
            "model_profile_digest": model_profile.model_fingerprint,
            "family_id": resolved_family_id,
        }
    )

    engine._check_or_fail(context)

    initial_run = RunRecord(
        run_id=run_id,
        mode="evaluate",
        status="RUNNING",
        dataset_version=effective_ds_ver,
        program_id=program_id,
        request_key=request_key,
        revision=locked_revision,
        phase="EVALUATING",
    )
    repo.root["runs"][run_id] = repo.put(initial_run)
    repo.root["active"] = run_id
    repo.root.setdefault("run_metadata", {})[run_id] = repo.put(
        _RunMetadata(
            run_id=run_id,
            family_id=resolved_family_id,
            dataset_version=effective_ds_ver,
            split=split,
            program_id=program_id,
            spec_id=prog.spec_id,
            model_profile_id=model_profile.profile_id,
            model_profile_digest=model_profile.model_fingerprint,
            seen_sample_ids=seen_ids,
        )
    )
    reserve_commit_id = f"reserve:{run_id}:{uuid.uuid4().hex}"
    cur_rev = repo.commit(locked_revision, commit_id=reserve_commit_id, run_id=run_id)

    try:
        context.check()
        report = engine._evaluate(
            task_def.targets,
            evaluation_policy,
            eval_ds,
            context,
            program=program,
            candidate_ref=candidate_ref,
        )
        context.check()

        if report.records is not None:
            repo.root.setdefault("records", {})[f"{run_id}:{report.candidate_id}"] = repo.put(
                tuple(report.records)
            )
        repo.root.setdefault("run_metadata", {})[run_id] = repo.put(
            _RunMetadata(
                run_id=run_id,
                family_id=resolved_family_id,
                dataset_version=effective_ds_ver,
                split=split,
                program_id=program_id,
                spec_id=prog.spec_id,
                model_profile_id=model_profile.profile_id,
                model_profile_digest=model_profile.model_fingerprint,
                records_digest=report.records_digest,
                seen_sample_ids=seen_ids,
            )
        )
        persisted_report = dataclasses.replace(report, records=None)
        repo.root["results"][run_id] = repo.put(persisted_report)
        final_run = RunRecord(
            run_id=run_id,
            mode="evaluate",
            status="SUCCEEDED",
            dataset_version=effective_ds_ver,
            program_id=program_id,
            request_key=request_key,
            revision=locked_revision,
            result_ref=run_id,
            phase="SUCCEEDED",
        )
        repo.root["runs"][run_id] = repo.put(final_run)
        repo.root["active"] = None
        engine._prepare_success(context)
        cur_rev = repo.commit(cur_rev, commit_id=f"finish:{run_id}", run_id=run_id)
    except CommitUnconfirmed:
        raise
    except RevisionConflictError:
        raise
    except Exception as exc:
        wrapped = context.fail(exc)
        engine._commit_terminal_failure(
            storage=storage,
            task_id=task_id,
            cur_rev=cur_rev,
            run_id=run_id,
            mode="evaluate",
            dataset_version=effective_ds_ver,
            program_id=program_id,
            has_sample_sets=False,
            request_key=request_key,
            locked_revision=locked_revision,
            sample_set_ref=None,
            diagnostic_ref=None,
            last_phase="EVALUATING",
            sealed_search=None,
            sealed_reports=(),
            wrapped_exc=wrapped,
            context=context,
        )
        if wrapped is exc:
            raise
        raise wrapped from exc

    context.finish()
    return report


def replay_predictions(
    engine: ManagedTasks,
    task_id: str,
    *,
    predictions: Iterable[PredictionInput],
    split: str,
    dataset_version: str | None = None,
    candidate_ref: tuple[str, str] | None = None,
    expected_revision: int | None = None,
    family_id: str | None = None,
    model_profile: ModelProfile | None = None,
    control: Any = None,
) -> EvaluationReport:
    """Offline-replay and score pre-existing predictions without requiring any gateway."""
    storage = engine._require_storage()
    _require_nonblank("task_id", task_id)
    _require_nonblank("split", split)
    if dataset_version is not None:
        _require_nonblank("dataset_version", dataset_version)
    if model_profile is not None and not isinstance(model_profile, ModelProfile):
        raise TypeError(
            f"model_profile must be ModelProfile or None, got {type(model_profile).__name__}"
        )
    candidate_ref = _validate_candidate_ref(candidate_ref)
    resolved_family_id = (
        _require_nonblank("family_id", family_id)
        if family_id is not None
        else DEFAULT_EVIDENCE_FAMILY_ID
    )
    pred_tuple = tuple(predictions)

    context = engine._context(control=control, replay=True, mode="evaluate")
    run_id = _require_nonblank("context.run_id", context.run_id)
    engine._check_or_fail(context)

    repo = Repository(storage, task_id)
    if repo.revision == 0:
        raise TaskNotFoundError(task_id)

    if run_id in repo.root["runs"]:
        existing_run: RunRecord = repo.get(repo.root["runs"][run_id])
        if (
            expected_revision is not None
            and existing_run.revision is not None
            and expected_revision != existing_run.revision
        ):
            raise CommitConflictError(
                task_id,
                run_id,
                f"Run {run_id!r} was registered at revision {existing_run.revision}, "
                f"not {expected_revision}",
            )
        start_repo = (
            Repository(storage, task_id, revision=existing_run.revision)
            if existing_run.revision is not None
            else repo
        )
        start_def = engine._load_definition(start_repo)
        eff_ds_ver = dataset_version or start_def.current_dataset_version
        if model_profile is not None:
            eff_prof_digest: str | None = model_profile.model_fingerprint
        else:
            _, _, seed_profile = engine._load_program_bundle(start_repo, start_def.seed_program_id)
            eff_prof_digest = seed_profile.model_fingerprint
        expected_key = _compute_request_key(
            {
                "op": "replay",
                "dataset_version": eff_ds_ver,
                "split": split,
                "candidate_ref": candidate_ref,
                "family_id": resolved_family_id,
                "model_profile_digest": eff_prof_digest,
                "predictions": pred_tuple,
            }
        )
        if existing_run.request_key != expected_key:
            raise CommitConflictError(
                task_id,
                run_id,
                f"Run {run_id!r} already exists with different replay parameters",
            )
        if existing_run.status != "SUCCEEDED":
            raise CommitConflictError(
                task_id,
                run_id,
                f"Run {run_id!r} already exists with status {existing_run.status!r}",
            )
        committed_report = repo.get(repo.root["results"][run_id])
        if not isinstance(committed_report, EvaluationReport):
            raise StorageCorruptionError(
                f"Expected EvaluationReport for run {run_id!r}, got {type(committed_report).__name__}"
            )
        hydrated_report = engine._hydrate_report_records(repo, run_id, committed_report)
        engine._prepare_success(context, committed=True)
        context.finish()
        return hydrated_report

    if expected_revision is not None:
        if type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("expected_revision must be a positive integer or None")
        if repo.revision != expected_revision:
            raise RevisionConflictError(task_id, expected_revision, repo.revision)
    locked_revision = repo.revision
    if repo.root["active"] is not None:
        raise RevisionConflictError(
            task_id,
            locked_revision,
            repo.revision,
            f"Task {task_id!r} has active run {repo.root['active']!r}",
        )

    task_def = engine._load_definition(repo)
    effective_ds_ver = dataset_version or task_def.current_dataset_version
    ds_ref = repo.root["datasets"].get(effective_ds_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
    dataset: Dataset = repo.get(ds_ref)
    eval_ds = dataset.partition(split)

    if model_profile is not None:
        effective_profile = model_profile
    else:
        _, _, effective_profile = engine._load_program_bundle(repo, task_def.seed_program_id)

    context.profile_id = effective_profile.profile_id
    evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
    SampleEvaluator(task_def.targets, evaluation_policy)

    if split == "test":
        engine._check_holdout(repo, task_def, dataset, candidate_ref[0] if candidate_ref else None)
    validate_evaluation_dataset(
        eval_ds,
        task_def.targets,
        feature_version=task_def.feature_version,
    )

    request_key = _compute_request_key(
        {
            "op": "replay",
            "dataset_version": effective_ds_ver,
            "split": split,
            "candidate_ref": candidate_ref,
            "family_id": resolved_family_id,
            "model_profile_digest": effective_profile.model_fingerprint,
            "predictions": pred_tuple,
        }
    )

    engine._check_or_fail(context)

    initial_run = RunRecord(
        run_id=run_id,
        mode="replay",
        status="RUNNING",
        dataset_version=effective_ds_ver,
        program_id=None,
        request_key=request_key,
        revision=locked_revision,
        phase="EVALUATING",
    )
    repo.root["runs"][run_id] = repo.put(initial_run)
    repo.root["active"] = run_id
    repo.root.setdefault("run_metadata", {})[run_id] = repo.put(
        _RunMetadata(
            run_id=run_id,
            family_id=resolved_family_id,
            dataset_version=effective_ds_ver,
            split=split,
            program_id=None,
            model_profile_id=effective_profile.profile_id,
            model_profile_digest=effective_profile.model_fingerprint,
        )
    )
    reserve_commit_id = f"reserve:{run_id}:{uuid.uuid4().hex}"
    cur_rev = repo.commit(locked_revision, commit_id=reserve_commit_id, run_id=run_id)

    try:
        context.check()
        report = engine._evaluate(
            task_def.targets,
            evaluation_policy,
            eval_ds,
            context,
            predictions=pred_tuple,
            candidate_ref=candidate_ref,
        )
        context.check()

        if report.records is not None:
            repo.root.setdefault("records", {})[f"{run_id}:{report.candidate_id}"] = repo.put(
                tuple(report.records)
            )
        repo.root.setdefault("run_metadata", {})[run_id] = repo.put(
            _RunMetadata(
                run_id=run_id,
                family_id=resolved_family_id,
                dataset_version=effective_ds_ver,
                split=split,
                program_id=None,
                model_profile_id=effective_profile.profile_id,
                model_profile_digest=effective_profile.model_fingerprint,
                records_digest=report.records_digest,
            )
        )
        persisted_report = dataclasses.replace(report, records=None)
        repo.root["results"][run_id] = repo.put(persisted_report)
        final_run = RunRecord(
            run_id=run_id,
            mode="replay",
            status="SUCCEEDED",
            dataset_version=effective_ds_ver,
            program_id=None,
            request_key=request_key,
            revision=locked_revision,
            result_ref=run_id,
            phase="SUCCEEDED",
        )
        repo.root["runs"][run_id] = repo.put(final_run)
        repo.root["active"] = None
        engine._prepare_success(context)
        cur_rev = repo.commit(cur_rev, commit_id=f"finish:{run_id}", run_id=run_id)
    except CommitUnconfirmed:
        raise
    except RevisionConflictError:
        raise
    except Exception as exc:
        wrapped = context.fail(exc)
        engine._commit_terminal_failure(
            storage=storage,
            task_id=task_id,
            cur_rev=cur_rev,
            run_id=run_id,
            mode="replay",
            dataset_version=effective_ds_ver,
            program_id=None,
            has_sample_sets=False,
            request_key=request_key,
            locked_revision=locked_revision,
            sample_set_ref=None,
            diagnostic_ref=None,
            last_phase="EVALUATING",
            sealed_search=None,
            sealed_reports=(),
            wrapped_exc=wrapped,
            context=context,
        )
        if wrapped is exc:
            raise
        raise wrapped from exc

    context.finish()
    return report


def compare_results(
    engine: ManagedTasks,
    task_id: str,
    *,
    report_refs: Sequence[str | tuple[str, str]],
    baseline_ref: str | tuple[str, str] | None = None,
    expected_revision: int | None = None,
    comparison_ref: str | None = None,
    commit_id: str | None = None,
    context: ExecutionContext | None = None,
) -> ComparisonSummary:
    """Align and compare persisted evaluation reports across runs and commit a summary."""
    _require_nonblank("task_id", task_id)
    if not report_refs:
        raise ValueError("report_refs must be a non-empty sequence")
    if comparison_ref is not None:
        _require_nonblank("comparison_ref", comparison_ref)

    repo, locked_revision = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    task_def = engine._load_definition(repo)

    resolved_entries: list[
        tuple[EvaluationReport, tuple[PredictionRecord, ...], _RunMetadata | None, str]
    ] = []
    if baseline_ref is not None:
        base_entry = _extract_report_from_run(repo, baseline_ref)
        base_key = (base_entry[0].run_id, base_entry[0].candidate_id)
        for ref in report_refs:
            entry = _extract_report_from_run(repo, ref)
            key = (entry[0].run_id, entry[0].candidate_id)
            if key == base_key:
                continue
            resolved_entries.append(entry)
    else:
        if len(report_refs) < 2:
            raise ValueError(
                "compare_results requires at least two report_refs (baseline and candidate)"
            )
        base_entry = _extract_report_from_run(repo, report_refs[0])
        base_key = (base_entry[0].run_id, base_entry[0].candidate_id)
        for ref in report_refs[1:]:
            resolved_entries.append(_extract_report_from_run(repo, ref))

    if not resolved_entries:
        raise ValueError("compare_results requires at least one candidate report distinct from baseline")

    base_report, base_records, base_meta, _ = base_entry
    if base_report.dataset_version is None:
        raise ValueError("Baseline report is missing dataset_version")
    ds_ver = base_report.dataset_version
    split = base_report.split
    base_profile_id = base_meta.model_profile_id if base_meta is not None else None
    base_profile_digest = base_meta.model_profile_digest if base_meta is not None else None

    ds_ref = repo.root["datasets"].get(ds_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{ds_ver}")
    dataset: Dataset = repo.get(ds_ref)
    eval_ds = dataset.partition(split)

    seen_cand_keys: set[tuple[str, str]] = {base_key}
    comparisons: dict[tuple[str, str], EvaluationComparison] = {}
    ordered_refs: list[tuple[str, str]] = [base_key]

    for cand_report, cand_records, cand_meta, _ in resolved_entries:
        cand_key = (cand_report.run_id, cand_report.candidate_id)
        if cand_key in seen_cand_keys:
            raise ValueError(f"Duplicate report reference in compare_results: {cand_key!r}")
        seen_cand_keys.add(cand_key)

        cand_profile_digest = cand_meta.model_profile_digest if cand_meta is not None else None
        if (
            base_profile_digest is not None
            and cand_profile_digest is not None
            and cand_profile_digest != base_profile_digest
        ):
            raise ValueError(
                f"Incompatible model_profile_digest between baseline ({base_profile_digest!r}) "
                f"and candidate {cand_key!r} ({cand_profile_digest!r})"
            )

        comp = compare_reports(
            base_report,
            cand_report,
            eval_ds,
            baseline_records=base_records,
            candidate_records=cand_records,
            targets=task_def.targets,
        )
        comparisons[cand_key] = comp
        ordered_refs.append(cand_key)

    summary_ref = comparison_ref or _deterministic_ref(
        "cmp", ds_ver, split, base_key, tuple(ordered_refs)
    )
    summary = ComparisonSummary(
        ref=summary_ref,
        dataset_version=ds_ver,
        split=split,
        baseline=base_key,
        report_refs=tuple(ordered_refs),
        comparisons=comparisons,
        model_profile_id=base_profile_id,
        model_profile_digest=base_profile_digest,
    )

    comparisons_sec = repo.root.setdefault("comparisons", {})
    obj_ref = stage(context, repo, summary)
    if summary_ref in comparisons_sec and comparisons_sec[summary_ref] != obj_ref:
        raise CommitConflictError(
            task_id,
            summary_ref,
            f"Comparison ref {summary_ref!r} already exists with different content",
        )
    comparisons_sec[summary_ref] = obj_ref
    effective_commit_id = (
        _require_nonblank("commit_id", commit_id)
        if commit_id is not None
        else f"compare:{summary_ref}:{locked_revision}"
    )
    publish(context, repo, locked_revision, effective_commit_id)
    return summary
