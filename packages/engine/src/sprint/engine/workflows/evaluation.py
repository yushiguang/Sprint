"""Persisted Schema v2 evaluation and comparison workflows."""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Sequence
from typing import Any

from .._contracts import Dataset, RuntimeConfig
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
)
from .._persistence import Repository
from .._runtime import ExecutionContext
from ..data import validate_evaluation_dataset
from ..metrics import EvaluationComparison, EvaluationReport, compare_reports
from ..results import PredictionRecord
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
)
from ._preparation import (
    validate_program_options,
    validate_publication,
)
from ._publication import publish, stage
from .validation import require_unbound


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
    """Restore a persisted Program (ClassificationSpec x model_id x InferenceSpec), evaluate it, and commit."""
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
    prog, spec = engine._load_program_bundle(start, program_id)
    runtime = pinned_runtime or engine.runtime
    if previous is not None:
        context = engine._context(control=control, mode="evaluate", **runtime_args(pinned_runtime))
        engine._check_or_fail(context)
        with before_reservation(context):
            run_id = previous.run.run_id
            prev_meta = previous.finish.get(previous.finish.root["run_metadata"][run_id])
            request_key = _compute_request_key(
                {
                    "op": "evaluate",
                    "revision": locked_revision,
                    "dataset_version": effective_ds_ver,
                    "split": split,
                    "program_id": program_id,
                    "spec_id": spec.spec_id,
                    "spec_digest": spec.spec_digest,
                    "model_id": prog.model_id,
                    "inference": prog.inference,
                    "model_fingerprint": prev_meta.model_fingerprint,
                    "family_id": resolved_family_id,
                    "runtime": runtime,
                }
            )
            return _redeliver(engine, previous, request_key, context)

    gateway = getattr(engine, "gateway", None)
    if gateway is None:
        raise ValueError("ModelGateway is required for evaluate()")

    task_caps, task_fingerprint, _, _ = engine._for_run(prog.model_id, prog.inference)
    request_key = _compute_request_key(
        {
            "op": "evaluate",
            "revision": locked_revision,
            "dataset_version": effective_ds_ver,
            "split": split,
            "program_id": program_id,
            "spec_id": spec.spec_id,
            "spec_digest": spec.spec_digest,
            "model_id": prog.model_id,
            "inference": prog.inference,
            "model_fingerprint": task_fingerprint,
            "family_id": resolved_family_id,
            "runtime": runtime,
        }
    )

    ds_ref = repo.root["datasets"].get(effective_ds_ver)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
    dataset: Dataset = repo.get(ds_ref)
    eval_ds = dataset.partition(split)

    context = engine._context(
        control=control,
        mode="evaluate",
        task_model_id=prog.model_id,
        task_inference=prog.inference,
        task_capabilities=task_caps,
        **runtime_args(pinned_runtime),
    )
    engine._check_or_fail(context)
    with before_reservation(context):
        run_id = _require_nonblank("context.run_id", context.run_id)
        context.profile_id = prog.model_id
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
                model_id=prog.model_id,
                model_fingerprint=task_fingerprint,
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
                model_id=prog.model_id,
                model_fingerprint=task_fingerprint,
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
    base_model_id = base_meta.model_id if base_meta is not None else None
    base_model_fingerprint = base_meta.model_fingerprint if base_meta is not None else None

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

        cand_model_fingerprint = cand_meta.model_fingerprint if cand_meta is not None else None
        if (
            base_model_fingerprint is not None
            and cand_model_fingerprint is not None
            and cand_model_fingerprint != base_model_fingerprint
        ):
            raise ValueError(
                f"Incompatible model_fingerprint between baseline ({base_model_fingerprint!r}) "
                f"and candidate {cand_key!r} ({cand_model_fingerprint!r})"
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
        model_id=base_model_id,
        model_fingerprint=base_model_fingerprint,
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
