"""Persisted Schema v2 evaluation, replay, and comparison workflows."""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

from .._contracts import Dataset, ModelProfile, RuntimeConfig
from .._evaluation import SampleEvaluator
from .._managed import (
    DEFAULT_EVIDENCE_FAMILY_ID,
    ComparisonSummary,
    ManagedTasks,
    TaskDefinition,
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
from ..results import PredictionInput, PredictionRecord, SearchResult
from ..storage import (
    CommitUnconfirmed,
    ObjectNotFoundError,
    RevisionConflictError,
    StorageCorruptionError,
)
from ..tasks import RunRecord
from ._bindings import (
    CommittedRun,
    before_reservation,
    request_snapshot,
    runtime_args,
    validate_profile_binding,
)
from ._preparation import (
    snapshot,
    validate_program_options,
    validate_publication,
    validate_replay_inputs,
)
from ._publication import publish, stage
from .validation import load_program_bundle, require_unbound


def resolve_replay_profile(
    engine: ManagedTasks,
    repo: Repository,
    task_def: TaskDefinition,
    candidate_ref: tuple[str, str] | None,
    model_profile: ModelProfile | None,
) -> ModelProfile:
    """Resolve replay metadata offline. External references have no local candidate bundle."""
    profile = _replay_profile(engine, repo, task_def, candidate_ref, model_profile)
    validate_profile_binding(repo, profile)
    return profile


def _replay_profile(
    engine: ManagedTasks,
    repo: Repository,
    task_def: TaskDefinition,
    candidate_ref: tuple[str, str] | None,
    model_profile: ModelProfile | None,
) -> ModelProfile:
    if candidate_ref is None or candidate_ref[0] not in repo.root["runs"]:
        return model_profile or engine._load_program_bundle(repo, task_def.seed_program_id)[2]

    # An explicit model overrides the default, never the provenance of a local candidate.
    # The search seal also covers runs whose subsequent test phase did not succeed.
    run_id, candidate_id = candidate_ref
    run = repo.get(repo.root["runs"][run_id])
    revision = repo._storage.find_commit(repo.task_id, f"seal-search:{run_id}")
    if (
        not isinstance(run, RunRecord)
        or run.run_id != run_id
        or run.mode not in ("search", "run")
        or type(run.revision) is not int
        or type(revision) is not int
        or not 0 < run.revision < revision <= repo.revision
    ):
        raise ValueError("candidate_ref does not identify a sealed search")
    sealed = Repository(repo._storage, repo.task_id, revision)
    ref = sealed.root["runs"].get(run_id)
    source = sealed.get(ref) if ref else None
    if (
        not isinstance(source, RunRecord)
        or source.run_id != run_id
        or source.mode != run.mode
        or source.revision != run.revision
        or source.request_key != run.request_key
        or source.dataset_version != run.dataset_version
        or source.program_id != run.program_id
    ):
        raise StorageCorruptionError("Replay candidate_ref disagrees with its search seal")
    search = getattr(source.partial, "search", None)
    if not isinstance(search, SearchResult) or search.run_id != run_id:
        raise ValueError("candidate_ref does not identify a sealed search")
    matches = [c for c in search.candidates if c.candidate_id == candidate_id]
    if len(matches) != 1 or not matches[0].program_id:
        raise ValueError("Missing or ambiguous candidate_ref program")
    _, spec, profile = load_program_bundle(repo, matches[0].program_id, original=sealed)
    if (spec.search_run_id, spec.candidate_id) != candidate_ref:
        raise StorageCorruptionError("Replay candidate and program binding disagree")
    return model_profile or profile


def _redeliver(
    engine: ManagedTasks, previous: CommittedRun, request_key: str, context: Any
) -> EvaluationReport:
    report = previous.result(request_key)
    run_id = previous.run.run_id
    if not isinstance(report, EvaluationReport) or report.run_id != run_id:
        raise StorageCorruptionError(f"Invalid committed report for run {run_id!r}")
    hydrated = engine._hydrate_report_records(previous.finish, run_id, report)
    engine._prepare_success(context, committed=True)
    context.finish()
    return hydrated


def _check_evaluation_keys(repo: Repository, run_id: str, candidate_id: str) -> None:
    for section in ("results", "run_metadata"):
        require_unbound(repo, section, run_id)
    require_unbound(repo, "records", f"{run_id}:{candidate_id}")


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
    pinned_runtime: RuntimeConfig | None = None,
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
    supplied_run_id = getattr(control, "run_id", None) if control is not None else None
    if supplied_run_id is not None:
        _require_nonblank("context.run_id", supplied_run_id)

    start, previous = request_snapshot(repo, supplied_run_id, expected_revision, "evaluate")
    locked_revision = start.revision
    task_def = engine._load_definition(start)
    effective_ds_ver = dataset_version or task_def.current_dataset_version
    prog, spec, model_profile = engine._load_program_bundle(start, program_id)
    runtime = pinned_runtime or engine.runtime
    request_key = _compute_request_key(
        {
            "op": "evaluate",
            "revision": locked_revision,
            "dataset_version": effective_ds_ver,
            "split": split,
            "program_id": program_id,
            "spec_id": spec.spec_id,
            "spec_digest": spec.spec_digest,
            "model_profile_id": model_profile.profile_id,
            "model_profile_digest": model_profile.model_fingerprint,
            "family_id": resolved_family_id,
            "runtime": runtime,
        }
    )
    if previous is not None:
        context = engine._context(control=control, mode="evaluate", **runtime_args(pinned_runtime))
        engine._check_or_fail(context)
        with before_reservation(context):
            return _redeliver(engine, previous, request_key, context)

    engine = engine._for_run(model_profile)
    gateway = getattr(engine, "gateway", None)
    if gateway is None:
        raise ValueError("ModelGateway is required for evaluate()")

    ds_ref = repo.root["datasets"].get(effective_ds_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
    dataset: Dataset = repo.get(ds_ref)
    eval_ds = dataset.partition(split)

    validate_profile_binding(repo, model_profile)
    gw_errors = gateway.validate_profile(model_profile)
    if gw_errors:
        raise ValueError("; ".join(gw_errors))

    context = engine._context(
        control=control,
        replay=False,
        mode="evaluate",
        task_profile=model_profile,
        **runtime_args(pinned_runtime),
    )
    engine._check_or_fail(context)
    with before_reservation(context):
        run_id = _require_nonblank("context.run_id", context.run_id)
        context.profile_id = model_profile.profile_id
        if split == "test":
            engine._check_holdout(repo, task_def, dataset, spec.search_run_id)
        program = engine._restore_and_verify(spec, task_def)
        validate_program_options(program)
        evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
        SampleEvaluator(task_def.targets, evaluation_policy)

        input_specs = (
            task_def.spec_definition.spec.inputs
            if task_def.spec_definition is not None and task_def.spec_definition.spec is not None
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
        _check_evaluation_keys(repo, run_id, candidate_ref[1])
        context.check()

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
                spec_digest=prog.spec_digest,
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
                spec_digest=prog.spec_digest,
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
    pinned_runtime: RuntimeConfig | None = None,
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
    pred_tuple = snapshot(tuple(predictions))

    runtime = pinned_runtime or engine.runtime
    context = engine._context(
        control=control, replay=True, mode="evaluate", **runtime_args(pinned_runtime)
    )
    engine._check_or_fail(context)
    with before_reservation(context):
        run_id = _require_nonblank("context.run_id", context.run_id)
        repo = Repository(storage, task_id)
        start, previous = request_snapshot(repo, run_id, expected_revision, "replay")
        locked_revision = start.revision
        task_def = engine._load_definition(start)
        effective_ds_ver = dataset_version or task_def.current_dataset_version
        # A committed retry must not consult a newer global model catalog.
        effective_profile = _replay_profile(
            engine, start, task_def, candidate_ref, model_profile
        )
        request_key = _compute_request_key(
            {
                "op": "replay",
                "revision": locked_revision,
                "dataset_version": effective_ds_ver,
                "split": split,
                "candidate_ref": candidate_ref,
                "family_id": resolved_family_id,
                "model_profile_id": effective_profile.profile_id,
                "model_profile_digest": effective_profile.model_fingerprint,
                "predictions": pred_tuple,
                "runtime": runtime,
            }
        )
        if previous is not None:
            return _redeliver(engine, previous, request_key, context)
        validate_profile_binding(repo, effective_profile)

        ds_ref = repo.root["datasets"].get(effective_ds_ver)
        if ds_ref is None:
            raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
        dataset: Dataset = repo.get(ds_ref)
        eval_ds = dataset.partition(split)

        context.profile_id = effective_profile.profile_id
        evaluation_policy = _decode_evaluation_policy(task_def.evaluation)

        if split == "test":
            engine._check_holdout(repo, task_def, dataset, candidate_ref[0] if candidate_ref else None)
        validate_evaluation_dataset(
            eval_ds,
            task_def.targets,
            feature_version=task_def.feature_version,
        )

        validate_replay_inputs(eval_ds, task_def.targets, evaluation_policy, pred_tuple)
        _check_evaluation_keys(repo, run_id, candidate_ref[1] if candidate_ref else "0")
        context.check()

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
        if effective_profile.profile_id not in repo.root.get("models", {}):
            repo.root.setdefault("models", {})[effective_profile.profile_id] = repo.put(
                effective_profile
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


def prepare_comparison(
    repo: Repository,
    task_def: TaskDefinition,
    report_refs: Sequence[str | tuple[str, str]],
    baseline_ref: str | tuple[str, str] | None = None,
    comparison_ref: str | None = None,
) -> ComparisonSummary:
    """Read, align and compare reports without staging objects or publishing a root."""
    if not report_refs:
        raise ValueError("report_refs must be a non-empty sequence")
    if comparison_ref is not None:
        _require_nonblank("comparison_ref", comparison_ref)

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
        raise ValueError(
            "compare_results requires at least one candidate report distinct from baseline"
        )

    base_report, base_records, base_meta, _ = base_entry
    if base_report.dataset_version is None:
        raise ValueError("Baseline report is missing dataset_version")
    ds_ver = base_report.dataset_version
    split = base_report.split
    base_profile_id = base_meta.model_profile_id if base_meta is not None else None
    base_profile_digest = base_meta.model_profile_digest if base_meta is not None else None

    ds_ref = repo.root["datasets"].get(ds_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(repo.task_id, f"datasets:{ds_ver}")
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
    return ComparisonSummary(
        ref=summary_ref,
        dataset_version=ds_ver,
        split=split,
        baseline=base_key,
        report_refs=tuple(ordered_refs),
        comparisons=comparisons,
        model_profile_id=base_profile_id,
        model_profile_digest=base_profile_digest,
    )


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
    repo, locked_revision = engine._open_repo_at(
        task_id,
        expected_revision=expected_revision,
        require_idle=True,
        commit_id=commit_id,
    )
    summary = prepare_comparison(
        repo, engine._load_definition(repo), report_refs, baseline_ref, comparison_ref
    )
    effective_commit_id = (
        _require_nonblank("commit_id", commit_id)
        if commit_id is not None
        else f"compare:{summary.ref}:{locked_revision}"
    )
    validate_publication(
        engine._require_storage(),
        repo,
        effective_commit_id,
        (("comparisons", summary.ref, summary),),
    )
    repo.root.setdefault("comparisons", {})[summary.ref] = stage(context, repo, summary)
    publish(context, repo, locked_revision, effective_commit_id)
    return summary
