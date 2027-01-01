"""Scope I baseline validation reuse resolution and offline verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .._contracts import ClassificationTarget, Dataset, EvaluationPolicy
from .._evaluation import SampleEvaluator
from .._persistence import Repository
from ..metrics import records_digest
from ..results import OptimizationResult, PredictionRecord, SearchResult
from ..tasks import RunRecord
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
    model_id: str
    model_fingerprint: str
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


class _ModelMismatch(ValueError):
    pass


def _is_uncaptured_search(repo: Repository, run: RunRecord, run_id: str, cid: str) -> bool:
    if run.result_ref != run_id or run_id not in repo.root.get("results", {}):
        return False
    result = repo.get(repo.root["results"][run_id])
    search = (
        result.search
        if run.mode == "run" and isinstance(result, OptimizationResult)
        else result
    )
    if not isinstance(search, SearchResult) or search.run_id != run_id:
        return False
    if search.validation_dataset_version is not None:
        return False
    if f"{run_id}:{cid}" in repo.root.get("validation_records", {}):
        return False
    meta = repo.get(repo.root["run_metadata"][run_id])
    return not meta.validation_records_digests


def resolve_baseline_validation(
    repo: Repository,
    *,
    dataset: Dataset,
    targets: tuple[ClassificationTarget, ...],
    evaluation_policy: EvaluationPolicy,
    program_id: str,
    model_id: str,
    model_fingerprint: str,
    baseline_evaluation: str | None = "auto",
) -> BaselineReuseResolution:
    """Resolve exactly one explicit source, or the newest verifiable auto match."""
    _require_nonblank("program_id", program_id)
    _require_nonblank("model_id", model_id)
    _require_nonblank("model_fingerprint", model_fingerprint)
    version = _require_nonblank("dataset.version", dataset.version)
    if baseline_evaluation is None:
        return BaselineReuseResolution(
            "disabled",
            False,
            version,
            program_id,
            model_id,
            model_fingerprint,
            reason="disabled",
        )

    _require_nonblank("baseline_evaluation", baseline_evaluation)
    evaluator = SampleEvaluator(targets, evaluation_policy)
    warnings: list[str] = []

    def verify(ref: str) -> BaselineReuseResolution:
        kind: Literal["evaluate", "search"]
        if ref.startswith("search:"):
            kind = "search"
            (source,) = validation.search_evidence(
                repo, (ref,), version, dataset=dataset, evaluator=evaluator, require_success=True
            )
            rows = source.records
            actual_program = source.program_id
            actual_fingerprint = source.model_fingerprint
            meta = repo.get(repo.root["run_metadata"][source.run_id])
            actual_model_id = meta.model_id
            program_matches = actual_program == program_id or (
                source.candidate_id == "0" and meta.program_id == program_id
            )
        else:
            kind = "evaluate"
            report = validation.report_evidence(
                repo, ref, version, "validation", dataset=dataset, evaluator=evaluator, baseline=True
            )
            if report.records is None:
                raise ValueError("Missing validation rows")
            rows = tuple(report.records)
            actual_program = report.program_id
            actual_fingerprint = report.model_fingerprint
            meta = repo.get(repo.root["run_metadata"][report.report.run_id])
            actual_model_id = meta.model_id
            program_matches = actual_program == program_id
        if not program_matches:
            raise ValueError("Baseline program_id mismatch")
        if actual_model_id != model_id or actual_fingerprint != model_fingerprint:
            raise _ModelMismatch("Baseline model_id or model_fingerprint mismatch")
        return BaselineReuseResolution(
            mode="auto" if baseline_evaluation == "auto" else "explicit",
            reused=True,
            dataset_version=version,
            program_id=program_id,
            model_id=model_id,
            model_fingerprint=model_fingerprint,
            source_ref=ref,
            source_kind=kind,
            baseline_score=sum(row.score for row in rows) / len(rows),
            records_digest=records_digest(rows),
            records=rows,
            reason=f"matched_{kind}",
            warnings=tuple(warnings),
        )

    if baseline_evaluation != "auto":
        return verify(baseline_evaluation)

    reasons: set[str] = set()
    for run_id in reversed(repo.root["runs"]):
        ref = run_id
        try:
            run = repo.get(repo.root["runs"][run_id])
            if not isinstance(run, RunRecord) or run.run_id != run_id:
                raise ValueError("Invalid run binding")
            if run.status != "SUCCEEDED":
                continue
            if run.mode == "evaluate":
                if run.program_id != program_id:
                    continue
                meta = repo.get(repo.root["run_metadata"][run_id])
                if meta.split != "validation":
                    continue
                if run_id == "auto" or run_id.startswith("search:"):
                    raise ValueError("Ambiguous baseline reference")
            elif run.mode in ("search", "run"):
                # A captured candidate owns its generated Program key; candidate "0"
                # also matches the originating seed run.program_id.
                prefix, _, cid = program_id.rpartition(":")
                if prefix == f"prog:{run_id}":
                    ref = f"search:{run_id}:{cid}"
                elif run.program_id == program_id:
                    cid = "0"
                    ref = f"search:{run_id}:0"
                else:
                    continue
            else:
                continue
            if run.dataset_version != version:
                reasons.add("dataset_version_mismatch")
                continue
            if run.mode in ("search", "run") and _is_uncaptured_search(repo, run, run_id, cid):
                continue
            return verify(ref)
        except Exception as exc:  # noqa: BLE001 - adapters can raise arbitrary read errors
            # Read failures are local to this source during auto selection. Never expose
            # backing-store exception text or suppress failures in explicit verification.
            reason = (
                "model_fingerprint_mismatch"
                if isinstance(exc, _ModelMismatch)
                else "verification_failed"
            )
            warnings.append(f"Skipped baseline {ref!r}: {reason}")
            reasons.add(reason)

    priority = ("verification_failed", "model_fingerprint_mismatch", "dataset_version_mismatch")
    reason = next((r for r in priority if r in reasons), "no_matching_validation")
    return BaselineReuseResolution(
        "auto",
        False,
        version,
        program_id,
        model_id,
        model_fingerprint,
        reason=reason,
        warnings=tuple(warnings),
    )
