"""Scope I baseline validation reuse resolution and offline verification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .._contracts import ClassificationTarget, Dataset, EvaluationPolicy, Program
from .._evaluation import verify_reused_validation_records
from .._persistence import Repository
from ..metrics import EvaluationReport, records_digest
from ..results import OptimizationResult, PredictionRecord, SearchResult
from ..sample_sets import _parse_search_ref
from ..storage import ObjectNotFoundError, StorageCorruptionError
from . import validation

__all__ = [
    "BaselineReuseResolution",
    "resolve_baseline_validation",
]


@dataclass(frozen=True)
class BaselineReuseResolution:
    """Resolved baseline validation reuse decision pinned to a task revision snapshot."""

    mode: Literal["auto", "explicit", "disabled"]
    reused: bool
    dataset_version: str
    program_id: str
    model_profile_digest: str
    source_ref: str | None = None
    source_kind: Literal["evaluate", "search"] | None = None
    baseline_score: float | None = None
    records_digest: str | None = None
    records: tuple[PredictionRecord, ...] | None = None
    reason: str | None = None
    warnings: tuple[str, ...] = ()


def _require_nonblank(name: str, value: object) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _load_meta(repo: Repository, run_id: str) -> object | None:
    meta_ref = repo.root.get("run_metadata", {}).get(run_id)
    if meta_ref is None:
        return None
    return repo.get(meta_ref)


def _mean_score(records: tuple[PredictionRecord, ...]) -> float:
    return sum(r.score for r in records) / len(records)


def _load_evaluate_records(
    repo: Repository,
    run_id: str,
    report: EvaluationReport,
) -> tuple[PredictionRecord, ...]:
    if report.records is not None:
        return tuple(report.records)
    records_map = repo.root.get("records", {})
    rec_ref = records_map.get(f"{run_id}:{report.candidate_id}") or records_map.get(run_id)
    if rec_ref is None:
        raise ObjectNotFoundError(
            repo.task_id,
            f"records:{run_id}:{report.candidate_id}",
            f"Validation records unavailable for evaluate run {run_id!r}",
        )
    loaded = repo.get(rec_ref)
    if not isinstance(loaded, tuple) or not all(isinstance(r, PredictionRecord) for r in loaded):
        raise StorageCorruptionError(
            f"Invalid persisted validation records for evaluate run {run_id!r}"
        )
    return loaded


def _validate_evaluate_candidate(
    repo: Repository,
    *,
    run_id: str,
    dataset: Dataset,
    val_ds: object,
    targets: tuple[ClassificationTarget, ...],
    evaluation_policy: EvaluationPolicy,
    program_id: str,
    model_profile_digest: str,
    strict: bool,
) -> tuple[BaselineReuseResolution | None, str | None]:
    run_ref = repo.root["runs"].get(run_id)
    if run_ref is None:
        if strict:
            raise ObjectNotFoundError(repo.task_id, f"runs:{run_id}")
        return None, None
    run = repo.get(run_ref)
    if getattr(run, "mode", None) != "evaluate":
        if strict:
            raise ValueError(
                f"Baseline run {run_id!r} has mode={getattr(run, 'mode', None)!r}, "
                "expected 'evaluate'"
            )
        return None, None
    if getattr(run, "status", None) != "SUCCEEDED":
        if strict:
            raise ValueError(
                f"Baseline run {run_id!r} has status={getattr(run, 'status', None)!r}, "
                "expected 'SUCCEEDED'"
            )
        return None, None

    meta = _load_meta(repo, run_id)
    meta_split = getattr(meta, "split", None)
    meta_ds_ver = getattr(meta, "dataset_version", None)
    meta_program_id = getattr(meta, "program_id", None)
    meta_profile_digest = getattr(meta, "model_profile_digest", None)
    meta_records_digest = getattr(meta, "records_digest", None)

    if meta_split != "validation":
        if strict:
            raise ValueError(
                f"Baseline run {run_id!r} split={meta_split!r}, expected 'validation'"
            )
        return None, None
    if meta_ds_ver != dataset.version or getattr(run, "dataset_version", None) != dataset.version:
        if strict:
            raise ValueError(
                f"Baseline run {run_id!r} dataset_version={meta_ds_ver!r} "
                f"does not match {dataset.version!r}"
            )
        return None, "dataset_version_mismatch"
    if meta_program_id != program_id or getattr(run, "program_id", None) != program_id:
        if strict:
            raise ValueError(
                f"Baseline run {run_id!r} program_id={meta_program_id!r} "
                f"does not match {program_id!r}"
            )
        return None, None
    if meta_profile_digest != model_profile_digest:
        if strict:
            raise ValueError(
                f"Baseline run {run_id!r} model_profile_digest={meta_profile_digest!r} "
                f"does not match {model_profile_digest!r}"
            )
        return None, "model_profile_digest_mismatch"

    result_ref = repo.root["results"].get(run_id)
    if result_ref is None:
        if strict:
            raise ObjectNotFoundError(repo.task_id, f"results:{run_id}")
        return None, "missing_result"
    report = repo.get(result_ref)
    if not isinstance(report, EvaluationReport):
        if strict:
            raise StorageCorruptionError(
                f"Baseline run {run_id!r} result decoded to {type(report).__name__}, "
                "expected EvaluationReport"
            )
        return None, "verification_failed"
    if report.split != "validation" or report.dataset_version != dataset.version:
        if strict:
            raise ValueError(
                f"Baseline report {run_id!r} split/version mismatch "
                f"(split={report.split!r}, dataset_version={report.dataset_version!r})"
            )
        return None, "verification_failed"

    expected_digest = meta_records_digest or report.records_digest
    try:
        raw_records = _load_evaluate_records(repo, run_id, report)
        verified = verify_reused_validation_records(
            val_ds,  # type: ignore[arg-type]
            targets,
            evaluation_policy,
            raw_records,
            expected_digest=expected_digest,
        )
        computed_mean = _mean_score(verified)
        if not math.isclose(computed_mean, report.mean_score, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Baseline report {run_id!r} mean_score={report.mean_score!r} "
                f"does not match recomputed score {computed_mean!r}"
            )
    except (ValueError, TypeError, ObjectNotFoundError, StorageCorruptionError) as exc:
        if strict:
            raise
        return None, f"verification_failed:{exc}"

    digest = records_digest(verified)
    return (
        BaselineReuseResolution(
            mode="explicit" if strict else "auto",
            reused=True,
            dataset_version=dataset.version or "",
            program_id=program_id,
            model_profile_digest=model_profile_digest,
            source_ref=run_id,
            source_kind="evaluate",
            baseline_score=computed_mean,
            records_digest=digest,
            records=verified,
            reason="matched_evaluate",
        ),
        None,
    )


def _validate_search_candidate(
    repo: Repository,
    *,
    run_id: str,
    candidate_id: str,
    dataset: Dataset,
    val_ds: object,
    targets: tuple[ClassificationTarget, ...],
    evaluation_policy: EvaluationPolicy,
    program_id: str,
    model_profile_digest: str,
    strict: bool,
) -> tuple[BaselineReuseResolution | None, str | None]:
    ref_str = f"search:{run_id}:{candidate_id}"
    run_ref = repo.root["runs"].get(run_id)
    if run_ref is None:
        if strict:
            raise ObjectNotFoundError(repo.task_id, f"runs:{run_id}")
        return None, None
    run = repo.get(run_ref)
    if getattr(run, "mode", None) not in ("search", "run"):
        if strict:
            raise ValueError(
                f"Baseline search ref {ref_str!r} references run mode "
                f"{getattr(run, 'mode', None)!r}"
            )
        return None, None
    if getattr(run, "status", None) != "SUCCEEDED":
        if strict:
            raise ValueError(
                f"Baseline search ref {ref_str!r} references run with status "
                f"{getattr(run, 'status', None)!r}, expected 'SUCCEEDED'"
            )
        return None, None

    result_ref = repo.root["results"].get(run_id)
    if result_ref is None:
        if strict:
            raise ObjectNotFoundError(repo.task_id, f"results:{run_id}")
        return None, None
    result = repo.get(result_ref)
    search = result.search if isinstance(result, OptimizationResult) else result
    if not isinstance(search, SearchResult) or search.run_id != run_id:
        if strict:
            raise ObjectNotFoundError(repo.task_id, run_id, "Sealed search unavailable")
        return None, None
    if search.validation_dataset_version is None:
        if strict:
            raise ObjectNotFoundError(
                repo.task_id, ref_str, f"Search validation records unavailable for {ref_str!r}"
            )
        return None, None
    if search.validation_dataset_version != dataset.version:
        if strict:
            raise ValueError(
                f"Baseline search ref {ref_str!r} validation_dataset_version="
                f"{search.validation_dataset_version!r} does not match {dataset.version!r}"
            )
        return None, "dataset_version_mismatch"

    candidate = next((c for c in search.candidates if c.candidate_id == candidate_id), None)
    if candidate is None:
        if strict:
            raise ObjectNotFoundError(
                repo.task_id, ref_str, f"Candidate {candidate_id!r} not found in run {run_id!r}"
            )
        return None, None
    if candidate.program_id != program_id:
        if strict:
            raise ValueError(
                f"Baseline search ref {ref_str!r} exported program_id={candidate.program_id!r} "
                f"does not match {program_id!r}"
            )
        return None, None

    prog_ref = repo.root["programs"].get(candidate.program_id)
    if prog_ref is None:
        if strict:
            raise ObjectNotFoundError(repo.task_id, f"programs:{candidate.program_id}")
        return None, "missing_program"
    exported_prog = repo.get(prog_ref)
    if not isinstance(exported_prog, Program):
        if strict:
            raise StorageCorruptionError(
                f"Program {candidate.program_id!r} decoded to {type(exported_prog).__name__}, "
                "expected Program"
            )
        return None, "verification_failed"
    if exported_prog.model_profile_digest != model_profile_digest:
        if strict:
            raise ValueError(
                f"Baseline search ref {ref_str!r} model_profile_digest="
                f"{exported_prog.model_profile_digest!r} does not match {model_profile_digest!r}"
            )
        return None, "model_profile_digest_mismatch"

    try:
        raw_records = validation.load_validation(repo, search, candidate_id)
        verified = verify_reused_validation_records(
            val_ds,  # type: ignore[arg-type]
            targets,
            evaluation_policy,
            raw_records,
        )
        computed_mean = _mean_score(verified)
    except (ValueError, TypeError, ObjectNotFoundError, StorageCorruptionError) as exc:
        if strict:
            raise
        return None, f"verification_failed:{exc}"

    digest = records_digest(verified)
    return (
        BaselineReuseResolution(
            mode="explicit" if strict else "auto",
            reused=True,
            dataset_version=dataset.version or "",
            program_id=program_id,
            model_profile_digest=model_profile_digest,
            source_ref=ref_str,
            source_kind="search",
            baseline_score=computed_mean,
            records_digest=digest,
            records=verified,
            reason="matched_search",
        ),
        None,
    )


def resolve_baseline_validation(
    repo: Repository,
    *,
    dataset: Dataset,
    targets: tuple[ClassificationTarget, ...],
    evaluation_policy: EvaluationPolicy,
    program_id: str,
    model_profile_digest: str,
    baseline_evaluation: str | None = "auto",
) -> BaselineReuseResolution:
    """Resolve reusable Scope I validation evidence pinned strictly to ``repo``'s snapshot.

    Modes:
    - ``None``: disable reuse (``reason="disabled"``).
    - ``"auto"``: scan ``reversed(repo.root["runs"])`` newest-first across independent
      ``evaluate`` runs and captured ``search:<run_id>:<cid>`` candidate records matching
      ``(program_id, model_profile_digest, dataset.version)``; skip unverifiable or
      mismatched entries and record a diagnostic reason/warning.
    - Explicit ref (``"<run_id>"`` or ``"search:<run_id>:<cid>"``): validate strictly
      and fail closed on any mismatch or verification failure.
    """
    _require_nonblank("program_id", program_id)
    _require_nonblank("model_profile_digest", model_profile_digest)
    ds_version = _require_nonblank("dataset.version", dataset.version)

    if baseline_evaluation is None:
        return BaselineReuseResolution(
            mode="disabled",
            reused=False,
            dataset_version=ds_version,
            program_id=program_id,
            model_profile_digest=model_profile_digest,
            reason="disabled",
        )

    _require_nonblank("baseline_evaluation", baseline_evaluation)
    val_ds = dataset.partition("validation")

    if baseline_evaluation != "auto":
        if baseline_evaluation.startswith("search:"):
            run_id, cid = _parse_search_ref(baseline_evaluation)
            res, _ = _validate_search_candidate(
                repo,
                run_id=run_id,
                candidate_id=cid,
                dataset=dataset,
                val_ds=val_ds,
                targets=targets,
                evaluation_policy=evaluation_policy,
                program_id=program_id,
                model_profile_digest=model_profile_digest,
                strict=True,
            )
            assert res is not None
            return res
        res, _ = _validate_evaluate_candidate(
            repo,
            run_id=baseline_evaluation,
            dataset=dataset,
            val_ds=val_ds,
            targets=targets,
            evaluation_policy=evaluation_policy,
            program_id=program_id,
            model_profile_digest=model_profile_digest,
            strict=True,
        )
        assert res is not None
        return res

    # Auto mode: scan newest-first in the pinned revision snapshot (INV-012).
    warnings: list[str] = []
    skip_reasons: list[str] = []
    for run_id in reversed(tuple(repo.root["runs"])):
        run_ref = repo.root["runs"][run_id]
        run = repo.get(run_ref)
        mode = getattr(run, "mode", None)
        if getattr(run, "status", None) != "SUCCEEDED":
            continue
        if mode == "evaluate":
            res, reason = _validate_evaluate_candidate(
                repo,
                run_id=run_id,
                dataset=dataset,
                val_ds=val_ds,
                targets=targets,
                evaluation_policy=evaluation_policy,
                program_id=program_id,
                model_profile_digest=model_profile_digest,
                strict=False,
            )
            if res is not None:
                return res
            if reason is not None:
                skip_reasons.append(reason)
                if reason.startswith("verification_failed") or reason == "model_profile_digest_mismatch":
                    warnings.append(f"Skipped baseline evaluate run {run_id!r}: {reason}")
        elif mode in ("search", "run"):
            result_ref = repo.root["results"].get(run_id)
            if result_ref is None:
                continue
            result = repo.get(result_ref)
            search = result.search if isinstance(result, OptimizationResult) else result
            if not isinstance(search, SearchResult) or search.validation_dataset_version is None:
                continue
            if search.validation_dataset_version != ds_version:
                continue
            for cand in search.candidates:
                if cand.program_id != program_id:
                    continue
                res, reason = _validate_search_candidate(
                    repo,
                    run_id=run_id,
                    candidate_id=cand.candidate_id,
                    dataset=dataset,
                    val_ds=val_ds,
                    targets=targets,
                    evaluation_policy=evaluation_policy,
                    program_id=program_id,
                    model_profile_digest=model_profile_digest,
                    strict=False,
                )
                if res is not None:
                    return res
                if reason is not None:
                    skip_reasons.append(reason)
                    if reason.startswith("verification_failed") or reason == "model_profile_digest_mismatch":
                        warnings.append(
                            f"Skipped baseline search:{run_id}:{cand.candidate_id}: {reason}"
                        )

    if any(r.startswith("verification_failed") for r in skip_reasons):
        summary_reason = "verification_failed"
    elif "model_profile_digest_mismatch" in skip_reasons:
        summary_reason = "model_profile_digest_mismatch"
    elif "dataset_version_mismatch" in skip_reasons:
        summary_reason = "dataset_version_mismatch"
    else:
        summary_reason = "no_matching_validation"

    return BaselineReuseResolution(
        mode="auto",
        reused=False,
        dataset_version=ds_version,
        program_id=program_id,
        model_profile_digest=model_profile_digest,
        reason=summary_reason,
        warnings=tuple(warnings),
    )
