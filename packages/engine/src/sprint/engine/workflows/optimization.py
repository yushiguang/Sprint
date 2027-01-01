"""Persisted Schema v2 optimization workflows with Scope I baseline validation reuse."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any, Literal, Protocol

from .._contracts import (
    ClassificationTask,
    Dataset,
    GEPAConfig,
    InferenceSpec,
    RuntimeConfig,
)
from .._evaluation import SampleEvaluator
from .._managed import (
    DEFAULT_EVIDENCE_FAMILY_ID,
    ManagedTasks,
    PartialRunState,
    _check_training_eligibility,
    _compute_request_key,
    _decode_evaluation_policy,
    _require_nonblank,
    _RunMetadata,
    _validate_candidate_id,
)
from .._persistence import Repository
from ..assets import (
    AssetError,
    bind_program,
    export_spec,
)
from ..data import validate_dataset
from ..diagnostics import DiagnosticReport, diagnose_dataset
from ..metrics import EvaluationReport
from ..results import (
    EvaluationResult,
    OptimizationResult,
    SearchCandidate,
    SearchResult,
)
from ..sample_sets import (
    SampleSetPlan,
    SampleSetResult,
)
from ..storage import (
    CommitConflictError,
    CommitUnconfirmed,
    ObjectNotFoundError,
    RevisionConflictError,
    StorageCorruptionError,
)
from ..tasks import RunRecord
from . import validation
from ._bindings import before_reservation, request_snapshot, runtime_args
from ._preparation import validate_program_options
from .baseline_reuse import resolve_baseline_validation


class _BaselineDecision(Protocol):
    """Common read-only surface of a Plan and a freshly verified resolution."""

    @property
    def mode(self) -> str: ...

    @property
    def reused(self) -> bool: ...

    @property
    def dataset_version(self) -> str: ...

    @property
    def program_id(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    @property
    def model_fingerprint(self) -> str: ...

    @property
    def source_ref(self) -> str | None: ...

    @property
    def source_kind(self) -> str | None: ...

    @property
    def records_digest(self) -> str | None: ...

    @property
    def baseline_score(self) -> float | None: ...


def _proof_binding(
    decision: _BaselineDecision | _RunMetadata,
) -> tuple[str | None, str | None, str | None, float | None]:
    """Identity of a verified source, or four nulls for a frozen fresh seed."""
    if isinstance(decision, _RunMetadata):
        return (
            decision.baseline_evaluation_ref,
            decision.baseline_source_kind,
            decision.baseline_records_digest,
            decision.baseline_score,
        )
    return (
        decision.source_ref,
        decision.source_kind,
        decision.records_digest,
        decision.baseline_score,
    )


def _check_search_keys(repo: Repository, run_id: str) -> None:
    """Reserve the candidate namespace, without confusing run IDs containing colons."""
    for section, prefix in (
        ("programs", f"prog:{run_id}"),
        ("specs", f"spec:{run_id}"),
        ("validation_records", run_id),
        ("records", run_id),
    ):
        for key in repo.root.get(section, {}):
            if key.rpartition(":")[0] == prefix or (section == "records" and key == run_id):
                raise CommitConflictError(repo.task_id, key, f"{section} key already bound: {key}")


def optimize(
    engine: ManagedTasks,
    task_id: str,
    *,
    mode: Literal["search", "run"] = "search",
    program_id: str,
    expected_revision: int | None = None,
    stop_condition: Any = None,
    sample_plan: SampleSetPlan | None = None,
    control: Any = None,
    optimizer: GEPAConfig | None = None,
    reflection_model_id: str | None = None,
    reflection_inference: InferenceSpec | None = None,
    baseline_evaluation: str | None = "auto",
    pinned_reuse: _BaselineDecision | None = None,
    pinned_runtime: RuntimeConfig | None = None,
) -> SearchResult | OptimizationResult:
    """Run persisted GEPA search (``mode='search'``) or full search+test (``mode='run'``)."""
    storage = engine._require_storage()
    _require_nonblank("task_id", task_id)
    _require_nonblank("program_id", program_id)
    if mode not in ("search", "run"):
        raise ValueError(f"mode must be 'search' or 'run', got {mode!r}")
    if sample_plan is not None and not isinstance(sample_plan, SampleSetPlan):
        raise TypeError(
            f"sample_plan must be SampleSetPlan or None, got {type(sample_plan).__name__}"
        )
    if sample_plan is not None and sample_plan.split == "validation":
        raise ValueError("Search validation evidence is only available via explicit diagnose()")
    if optimizer is not None and not isinstance(optimizer, GEPAConfig):
        raise TypeError(f"optimizer must be GEPAConfig or None, got {type(optimizer).__name__}")
    if reflection_model_id is not None:
        _require_nonblank("reflection_model_id", reflection_model_id)
    if reflection_inference is not None and not isinstance(reflection_inference, InferenceSpec):
        raise TypeError(
            f"reflection_inference must be InferenceSpec or None, "
            f"got {type(reflection_inference).__name__}"
        )
    if baseline_evaluation is not None:
        _require_nonblank("baseline_evaluation", baseline_evaluation)

    runtime = pinned_runtime or engine.runtime
    capture = runtime.capture_search_predictions

    repo = Repository(storage, task_id)
    supplied_run_id = getattr(control, "run_id", None) if control is not None else None
    if supplied_run_id is not None:
        _require_nonblank("context.run_id", supplied_run_id)

    start, previous = request_snapshot(repo, supplied_run_id, expected_revision, mode)
    locked_revision = start.revision
    task_def = engine._load_definition(start)
    dataset_version = task_def.current_dataset_version
    effective_program_id = program_id
    prog, baseline_spec = engine._load_program_bundle(start, effective_program_id)
    effective_refl_model_id = (
        prog.model_id if reflection_model_id is None else reflection_model_id
    )
    if reflection_inference is not None:
        effective_refl_inference = reflection_inference
    elif effective_refl_model_id == prog.model_id:
        effective_refl_inference = prog.inference
    else:
        effective_refl_inference = InferenceSpec()
    effective_optimizer = optimizer if optimizer is not None else task_def.optimizer

    def _validate_pinned_reuse(expected_model_fingerprint: str) -> None:
        if pinned_reuse is None:
            return
        requested_mode = (
            "disabled"
            if baseline_evaluation is None
            else "auto"
            if baseline_evaluation == "auto"
            else "explicit"
        )
        if (
            pinned_reuse.dataset_version != dataset_version
            or pinned_reuse.program_id != effective_program_id
            or pinned_reuse.model_id != prog.model_id
            or pinned_reuse.model_fingerprint != expected_model_fingerprint
            or pinned_reuse.mode != requested_mode
            or pinned_reuse.reused != (pinned_reuse.source_ref is not None)
            or pinned_reuse.source_ref == "auto"
            or requested_mode != "auto"
            and pinned_reuse.source_ref != baseline_evaluation
        ):
            raise ValueError(
                "Baseline decision does not match the request; replan before executing"
            )

    def key_for(
        decision: _BaselineDecision | _RunMetadata,
        *,
        task_fp: str,
        refl_fp: str,
    ) -> str:
        return _compute_request_key(
            {
                "op": "optimize",
                "mode": mode,
                "revision": locked_revision,
                "dataset_version": dataset_version,
                "program_id": effective_program_id,
                "spec_id": prog.spec_id,
                "spec_digest": prog.spec_digest,
                "model_id": prog.model_id,
                "inference": prog.inference,
                "model_fingerprint": task_fp,
                "reflection_model_id": effective_refl_model_id,
                "reflection_inference": effective_refl_inference,
                "reflection_model_fingerprint": refl_fp,
                "optimizer": effective_optimizer,
                "runtime": runtime,
                "baseline_evaluation": baseline_evaluation,
                "baseline_binding": _proof_binding(decision),
                "sample_plan": sample_plan,
                "has_stop_condition": stop_condition is not None,
            }
        )

    # A redelivery uses its original decision even when the source is no longer readable.
    if previous is not None:
        probe_context = engine._context(control=control, mode=mode, **runtime_args(pinned_runtime))
        engine._check_or_fail(probe_context)
        with before_reservation(probe_context):
            run_id = previous.run.run_id
            finish = previous.finish
            prev_meta = finish.get(finish.root["run_metadata"][run_id])
            _validate_pinned_reuse(prev_meta.model_fingerprint)
            decision = pinned_reuse or prev_meta
            committed = previous.result(
                key_for(
                    decision,
                    task_fp=prev_meta.model_fingerprint,
                    refl_fp=prev_meta.reflection_model_fingerprint,
                )
            )
            if isinstance(committed, SearchResult) and mode == "search" and committed.run_id == run_id:
                hydrated: SearchResult | OptimizationResult = engine._hydrate_search_result(
                    finish, task_def, committed
                )
            elif (
                isinstance(committed, OptimizationResult)
                and mode == "run"
                and committed.search.run_id == run_id
            ):
                hydrated_reports = {}
                for cid, report in committed.evaluation.reports.items():
                    if report.run_id != run_id or report.candidate_id != cid:
                        raise StorageCorruptionError(f"Invalid committed report for {run_id!r}")
                    hydrated_reports[cid] = engine._hydrate_report_records(finish, run_id, report)
                hydrated = dataclasses.replace(
                    committed,
                    search=engine._hydrate_search_result(finish, task_def, committed.search),
                    evaluation=dataclasses.replace(committed.evaluation, reports=hydrated_reports),
                )
            else:
                raise StorageCorruptionError(
                    f"Unexpected committed result for run {run_id!r}: {type(committed).__name__}"
                )
            engine._prepare_success(probe_context, committed=True)
            probe_context.finish()
            return hydrated

    gateway = getattr(engine, "gateway", None)
    if gateway is None:
        raise ValueError("ModelGateway is required for optimize()")

    task_caps, task_fp, refl_caps, refl_fp = engine._for_run(
        prog.model_id,
        prog.inference,
        effective_refl_model_id,
        effective_refl_inference,
    )
    assert refl_caps is not None and refl_fp is not None
    _validate_pinned_reuse(task_fp)

    ds_ref = repo.root["datasets"].get(dataset_version)
    if ds_ref is None:
        raise ObjectNotFoundError(task_id, f"datasets:{dataset_version}")
    dataset: Dataset = repo.get(ds_ref)

    context = engine._context(
        control=control,
        mode=mode,
        task_model_id=prog.model_id,
        task_inference=prog.inference,
        task_capabilities=task_caps,
        reflection_model_id=effective_refl_model_id,
        reflection_inference=effective_refl_inference,
        reflection_capabilities=refl_caps,
        **runtime_args(pinned_runtime),
    )
    engine._check_or_fail(context)
    with before_reservation(context):
        run_id = _require_nonblank("context.run_id", context.run_id)
        context.profile_id = prog.model_id
        _check_search_keys(repo, run_id)
        for section in ("results", "run_metadata", "sealed_searches"):
            validation.require_unbound(repo, section, run_id)
        baseline_program = engine._restore_and_verify(baseline_spec, task_def)
        validate_program_options(baseline_program)

        evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
        SampleEvaluator(task_def.targets, evaluation_policy)

        input_specs = (
            task_def.spec_definition.spec.inputs
            if task_def.spec_definition is not None and task_def.spec_definition.spec is not None
            else None
        )
        validate_dataset(
            dataset,
            task_def.targets,
            require_test=(mode == "run"),
            program=baseline_program,
            input_specs=input_specs,
            contrast_library=task_def.contrast_library,
            objectives=evaluation_policy.objectives,
            feature_version=task_def.feature_version,
        )
        _check_training_eligibility(dataset, task_def.targets)

        # A planned miss is a decision too. Never rescan "auto" during a Plan execution.
        selected = baseline_evaluation if pinned_reuse is None else pinned_reuse.source_ref
        try:
            reuse = resolve_baseline_validation(
                repo,
                dataset=dataset,
                targets=task_def.targets,
                evaluation_policy=evaluation_policy,
                program_id=effective_program_id,
                model_id=prog.model_id,
                model_fingerprint=task_fp,
                baseline_evaluation=selected,
            )
        except Exception as exc:
            if pinned_reuse is None:
                raise
            raise ValueError(
                "Selected baseline unavailable or invalid; replan before executing"
            ) from exc
        if pinned_reuse is not None and (
            reuse.reused != pinned_reuse.reused
            or reuse.dataset_version != pinned_reuse.dataset_version
            or reuse.program_id != pinned_reuse.program_id
            or reuse.model_id != pinned_reuse.model_id
            or reuse.model_fingerprint != pinned_reuse.model_fingerprint
            or _proof_binding(reuse) != _proof_binding(pinned_reuse)
        ):
            raise ValueError("Selected baseline changed; replan before executing")
        runtime_task = ClassificationTask(
            program=baseline_program,
            targets=task_def.targets,
            dataset=dataset,
            evaluation=evaluation_policy,
            optimizer=effective_optimizer,
            contrast_library=task_def.contrast_library,
        )
        engine._validate_optimizer(runtime_task, stop_condition, reuse_seed=reuse.reused)

        # Precompute sample sets during VALIDATING before reserving / calling models.
        published_sample_set: SampleSetResult | None = None
        summary_sample_set: SampleSetResult | None = None
        published_diag: DiagnosticReport | None = None
        sample_set_ref: str | None = None
        diagnostic_ref: str | None = None
        if sample_plan is not None:
            diag_ds = dataset.partition(sample_plan.split)
            evidence_sources = engine._build_evidence_sources(
                repo, sample_plan, dataset_version=dataset_version
            )
            diag_report = diagnose_dataset(
                dataset=diag_ds,
                targets=task_def.targets,
                policy=sample_plan.policy,
                sources=evidence_sources,
                contrast_library=task_def.contrast_library,
                reference=sample_plan.reference,
            )
            sample_set_ref = f"ss:{run_id}"
            diagnostic_ref = sample_set_ref
            for section in ("samples", "diagnostics"):
                validation.require_unbound(repo, section, sample_set_ref)
            published_sample_set = dataclasses.replace(diag_report.sample_sets, ref=sample_set_ref)
            summary_sample_set = dataclasses.replace(published_sample_set, members=None)
            published_diag = dataclasses.replace(diag_report, sample_sets=published_sample_set)

        request_key = key_for(reuse, task_fp=task_fp, refl_fp=refl_fp)
        context.check()

        # Commit 1: Reserve active run atomically BEFORE any model call.
        initial_run = RunRecord(
            run_id=run_id,
            mode=mode,
            status="RUNNING",
            dataset_version=dataset_version,
            program_id=effective_program_id,
            has_sample_sets=False,
            request_key=request_key,
            revision=locked_revision,
            phase="VALIDATING",
        )
        repo.root["runs"][run_id] = repo.put(initial_run)
        repo.root["active"] = run_id
        run_metadata = _RunMetadata(
            run_id=run_id,
            family_id=DEFAULT_EVIDENCE_FAMILY_ID,
            dataset_version=dataset_version,
            split="test" if mode == "run" else "validation",
            program_id=effective_program_id,
            spec_id=prog.spec_id,
            spec_digest=prog.spec_digest,
            model_id=prog.model_id,
            model_fingerprint=task_fp,
            reflection_model_id=effective_refl_model_id,
            reflection_model_fingerprint=refl_fp,
            baseline_evaluation_ref=reuse.source_ref,
            baseline_records_digest=reuse.records_digest,
            baseline_source_kind=reuse.source_kind,
            baseline_score=reuse.baseline_score,
        )
        repo.root.setdefault("run_metadata", {})[run_id] = repo.put(run_metadata)
        reserve_commit_id = f"reserve:{run_id}:{uuid.uuid4().hex}"
        cur_rev = repo.commit(locked_revision, commit_id=reserve_commit_id, run_id=run_id)

    last_phase = "VALIDATING"
    sample_sets_committed = False
    sealed_search: SearchResult | None = None
    sealed_search_ref: str | None = None
    sealed_reports: list[EvaluationReport] = []

    try:
        context.check()

        # Commit 1b (optional): Publish sample sets before exiting VALIDATING.
        if (
            published_sample_set is not None
            and published_diag is not None
            and sample_set_ref is not None
        ):
            context.check()
            repo.root["samples"][sample_set_ref] = repo.put(published_sample_set)
            repo.root["diagnostics"][sample_set_ref] = repo.put(published_diag)
            ss_run = dataclasses.replace(
                initial_run,
                has_sample_sets=True,
                sample_set_ref=sample_set_ref,
                diagnostic_ref=diagnostic_ref,
                phase="SEARCHING",
            )
            repo.root["runs"][run_id] = repo.put(ss_run)
            cur_rev = repo.commit(cur_rev, commit_id=f"{run_id}:sample_sets", run_id=run_id)
            sample_sets_committed = True
            context.check()

        last_phase = "SEARCHING"

        def _seal_search(search_res: SearchResult) -> SearchResult:
            nonlocal cur_rev, sealed_search, sealed_search_ref, last_phase
            if search_res.run_id != run_id or search_res.baseline_id != "0":
                raise ValueError("Search result does not match the reserved run or seed")
            _check_search_keys(repo, run_id)
            validation.require_unbound(repo, "sealed_searches", run_id)
            if capture:
                digests = validation.stage_validation(repo, search_res, dataset, run_id)
                context.check()
                repo.root["run_metadata"][run_id] = repo.put(
                    dataclasses.replace(run_metadata, validation_records_digests=digests)
                )
            live_cands: list[SearchCandidate] = []
            stripped_cands: list[SearchCandidate] = []
            for cand in search_res.candidates:
                _validate_candidate_id(cand.candidate_id)
                if cand.program is None:
                    raise AssetError(
                        f"SearchCandidate {cand.candidate_id!r} has no live program to export"
                    )
                spec_id = f"spec:{run_id}:{cand.candidate_id}"
                pid = f"prog:{run_id}:{cand.candidate_id}"
                validation.require_unbound(repo, "specs", spec_id)
                validation.require_unbound(repo, "programs", pid)
                exported_spec = export_spec(
                    cand.program,
                    spec_id=spec_id,
                    definition=task_def.spec_definition,
                    search_run_id=run_id,
                    candidate_id=cand.candidate_id,
                )
                if cand.candidate_id == "0" and exported_spec.spec_digest != prog.spec_digest:
                    raise AssetError("Search seed does not match the original ClassificationSpec")
                bound_prog = bind_program(pid, exported_spec, prog.model_id, prog.inference)
                repo.root.setdefault("specs", {})[spec_id] = repo.put(exported_spec)
                repo.root["programs"][pid] = repo.put(bound_prog)
                live_cands.append(dataclasses.replace(cand, program_id=pid))
                stripped_cands.append(dataclasses.replace(cand, program=None, program_id=pid))

            live_search = dataclasses.replace(
                search_res,
                candidates=tuple(live_cands),
                sample_sets=summary_sample_set,
            )
            stripped_search = dataclasses.replace(
                search_res,
                validation_records=None,
                candidates=tuple(stripped_cands),
                sample_sets=summary_sample_set,
            )
            next_phase = "EVALUATING" if mode == "run" else "SEALING"
            search_ref = repo.put(stripped_search)
            repo.root.setdefault("sealed_searches", {})[run_id] = search_ref
            partial_state = PartialRunState(
                search=None,
                search_ref=search_ref,
                completed_reports=(),
            )
            sealed_run = RunRecord(
                run_id=run_id,
                mode=mode,
                status="RUNNING",
                dataset_version=dataset_version,
                program_id=effective_program_id,
                has_sample_sets=sample_sets_committed,
                partial=partial_state,
                request_key=request_key,
                revision=locked_revision,
                sample_set_ref=sample_set_ref if sample_sets_committed else None,
                diagnostic_ref=diagnostic_ref if sample_sets_committed else None,
                stop_reason=(
                    getattr(stripped_search.statistics, "stop_reason", None)
                    if getattr(stripped_search, "statistics", None) is not None
                    else None
                ),
                phase=next_phase,
            )
            repo.root["runs"][run_id] = repo.put(sealed_run)
            context.check()
            cur_rev = repo.commit(cur_rev, commit_id=f"seal-search:{run_id}", run_id=run_id)
            sealed_search = stripped_search
            sealed_search_ref = search_ref
            last_phase = next_phase
            return live_search

        def _seal_report(report: EvaluationReport) -> None:
            nonlocal cur_rev
            _validate_candidate_id(report.candidate_id)
            records_sec = repo.root.setdefault("records", {})
            if report.records is not None:
                key = f"{run_id}:{report.candidate_id}"
                validation.require_unbound(repo, "records", key)
                records_sec[key] = repo.put(tuple(report.records))
            stripped_report = dataclasses.replace(report, records=None)
            updated_reports = (*sealed_reports, stripped_report)
            partial_state = PartialRunState(
                search=None,
                search_ref=sealed_search_ref,
                completed_reports=updated_reports,
                runtime_statistics=report.runtime_statistics,
            )
            progress_run = RunRecord(
                run_id=run_id,
                mode=mode,
                status="RUNNING",
                dataset_version=dataset_version,
                program_id=effective_program_id,
                has_sample_sets=sample_sets_committed,
                partial=partial_state,
                request_key=request_key,
                revision=locked_revision,
                sample_set_ref=sample_set_ref if sample_sets_committed else None,
                diagnostic_ref=diagnostic_ref if sample_sets_committed else None,
                stop_reason=(
                    getattr(sealed_search.statistics, "stop_reason", None)
                    if sealed_search is not None
                    and getattr(sealed_search, "statistics", None) is not None
                    else None
                ),
                phase="EVALUATING",
            )
            repo.root["runs"][run_id] = repo.put(progress_run)
            cur_rev = repo.commit(
                cur_rev,
                commit_id=f"seal-report:{run_id}:{report.candidate_id}",
                run_id=run_id,
            )
            sealed_reports.append(stripped_report)

        result = engine._execute(
            runtime_task,
            context,
            mode=mode,
            stop_condition=stop_condition,
            sample_sets=summary_sample_set,
            seal_search=_seal_search,
            seal_report=_seal_report,
            precomputed_seed_validation=reuse.records if reuse.reused else None,
        )

        context.check()

        if mode == "search":
            if not isinstance(result, SearchResult):
                raise TypeError(
                    f"_execute(mode='search') must return SearchResult, got {type(result).__name__}"
                )
            if sealed_search is None:
                result = _seal_search(result)
                assert sealed_search is not None
            persisted_result: Any = dataclasses.replace(
                sealed_search,
                runtime_statistics=result.runtime_statistics,
                sample_sets=summary_sample_set,
            )
            returned_result: SearchResult | OptimizationResult = dataclasses.replace(
                result, sample_sets=summary_sample_set
            )
            final_stop_reason = (
                getattr(persisted_result.statistics, "stop_reason", None)
                if getattr(persisted_result, "statistics", None) is not None
                else None
            )
        else:
            if not isinstance(result, OptimizationResult):
                raise TypeError(
                    f"_execute(mode='run') must return OptimizationResult, got {type(result).__name__}"
                )
            live_search_res = result.search
            if sealed_search is None:
                live_search_res = _seal_search(result.search)
                assert sealed_search is not None
            records_sec = repo.root.setdefault("records", {})
            persisted_reports: dict[str, EvaluationReport] = {}
            for cid, rep in result.evaluation.reports.items():
                rec_key = f"{run_id}:{rep.candidate_id}"
                if rep.records is not None:
                    if rec_key in records_sec:
                        if not any(r.candidate_id == cid for r in sealed_reports) or repo.get(
                            records_sec[rec_key]
                        ) != tuple(rep.records):
                            raise CommitConflictError(task_id, rec_key)
                    else:
                        records_sec[rec_key] = repo.put(tuple(rep.records))
                persisted_reports[cid] = dataclasses.replace(rep, records=None)
            persisted_search = dataclasses.replace(
                sealed_search,
                runtime_statistics=live_search_res.runtime_statistics,
                sample_sets=summary_sample_set,
            )
            persisted_result = OptimizationResult(
                search=persisted_search,
                evaluation=EvaluationResult(
                    reports=persisted_reports,
                    comparisons=dict(result.evaluation.comparisons),
                ),
                runtime_statistics=result.runtime_statistics,
            )
            returned_result = OptimizationResult(
                search=dataclasses.replace(live_search_res, sample_sets=summary_sample_set),
                evaluation=result.evaluation,
                runtime_statistics=result.runtime_statistics,
            )
            final_stop_reason = (
                getattr(persisted_search.statistics, "stop_reason", None)
                if getattr(persisted_search, "statistics", None) is not None
                else None
            )

        validation.require_unbound(repo, "results", run_id)
        repo.root["results"][run_id] = repo.put(persisted_result)
        final_run = RunRecord(
            run_id=run_id,
            mode=mode,
            status="SUCCEEDED",
            dataset_version=dataset_version,
            program_id=effective_program_id,
            has_sample_sets=sample_sets_committed,
            partial=None,
            error=None,
            request_key=request_key,
            revision=locked_revision,
            result_ref=run_id,
            sample_set_ref=sample_set_ref if sample_sets_committed else None,
            diagnostic_ref=diagnostic_ref if sample_sets_committed else None,
            stop_reason=final_stop_reason,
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
            mode=mode,
            dataset_version=dataset_version,
            program_id=effective_program_id,
            has_sample_sets=sample_sets_committed,
            request_key=request_key,
            locked_revision=locked_revision,
            sample_set_ref=sample_set_ref if sample_sets_committed else None,
            diagnostic_ref=diagnostic_ref if sample_sets_committed else None,
            last_phase=last_phase,
            sealed_search=sealed_search,
            sealed_search_ref=sealed_search_ref,
            sealed_reports=sealed_reports,
            wrapped_exc=wrapped,
            context=context,
        )
        if wrapped is exc:
            raise
        raise wrapped from exc

    context.finish()
    return returned_result
