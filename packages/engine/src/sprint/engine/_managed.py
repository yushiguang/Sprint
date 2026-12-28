"""Managed persisted task workflows mixed into OptimizationEngine."""

from __future__ import annotations

import dataclasses
import hashlib
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import dspy

from ._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
)
from ._evaluation import SampleEvaluator
from ._persistence import (
    Codec,
    Repository,
    _canonical_json,
    empty_root,
)
from ._persistence import resolve_commit as _resolve_commit
from .assets import (
    AssetCompatibilityError,
    AssetError,
    ProgramAsset,
    ProgramDefinition,
    _extract_profile_id,
    export_program,
    restore_program,
    verify_program,
)
from .data import (
    ContrastGroup,
    ContrastLibrary,
    DatasetValidationError,
    validate_dataset,
    validate_evaluation_dataset,
)
from .diagnostics import DiagnosticReport, EvidenceSource, SearchEvidence, diagnose_dataset
from .feedback import (
    AnnotationFeedback,
    ClassificationFeedback,
    CompositeFeedback,
    ContrastFeedback,
    ErrorCostFeedback,
    LabelPairRetriever,
)
from .metrics import EvaluationComparison, EvaluationReport, compare_reports
from .results import (
    EvaluationResult,
    OptimizationResult,
    PredictionInput,
    PredictionRecord,
    RuntimeStatistics,
    SearchCandidate,
    SearchResult,
)
from .sample_sets import (
    ReviewDecision,
    SampleSetPlan,
    SampleSetResult,
    TrustStatus,
    _clone_example,
    prepare_next_snapshot,
)
from .storage import (
    AccessDeniedError,
    CommitConflictError,
    CommitUnconfirmed,
    ObjectNotFoundError,
    RevisionConflictError,
    SerializationError,
    StorageCorruptionError,
    TaskNotFoundError,
    TaskStorage,
)
from .tasks import RunRecord, TaskView
from .tasks import load_task as _load_task
from .workflows import validation

__all__ = [
    "DEFAULT_EVIDENCE_FAMILY_ID",
    "ComparisonSummary",
    "ManagedTasks",
    "PartialRunState",
    "TaskDefinition",
]

DEFAULT_EVIDENCE_FAMILY_ID = "default"
_VERSION_SUFFIX_RE = re.compile(r"^(.*?)(\d+)$")
_INELIGIBLE_TRUST = frozenset(
    {TrustStatus.SUSPECT.value, TrustStatus.IN_REVIEW.value, TrustStatus.INVALID.value}
)


def _require_nonblank(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _validate_candidate_id(candidate_id: Any, *, field_name: str = "candidate_id") -> str:
    cid = _require_nonblank(field_name, candidate_id)
    if ":" in cid:
        raise ValueError(f"{field_name} must not contain ':' delimiter, got {candidate_id!r}")
    return cid


def _validate_candidate_ref(candidate_ref: Any) -> tuple[str, str] | None:
    if candidate_ref is None:
        return None
    if not isinstance(candidate_ref, tuple) or len(candidate_ref) != 2:
        raise ValueError("candidate_ref must be a (search_run_id, candidate_id) 2-tuple or None")
    search_run_id, candidate_id = candidate_ref
    _require_nonblank("candidate_ref[0]", search_run_id)
    _validate_candidate_id(candidate_id, field_name="candidate_ref[1]")
    return (search_run_id, candidate_id)


@dataclass(frozen=True)
class _FeedbackSpec:
    """Allowlisted serializable representation of built-in feedback providers."""

    kind: str
    config: Mapping[str, Any] = field(default_factory=dict)

    def __call__(self, context: Any) -> str | None:
        provider = _decode_feedback(self)
        if provider is None:
            return None
        return provider(context)


@dataclass(frozen=True)
class _RunMetadata:
    """Internal persisted provenance for evaluation, replay, and search runs."""

    run_id: str
    family_id: str
    dataset_version: str
    split: str | None = None
    program_id: str | None = None
    profile_id: str | None = None
    seen_sample_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PartialRunState:
    """Confirmed partial artifacts recorded on failure, cancellation, or interruption."""

    search: SearchResult | None = None
    completed_reports: tuple[EvaluationReport, ...] = ()
    active_candidate_id: str | None = None
    completed_samples: int = 0
    expected_samples: int | None = None
    runtime_statistics: RuntimeStatistics | None = None


@dataclass(frozen=True)
class ComparisonSummary:
    """Persisted cross-run comparison manifest readable via ``task.results.get_comparison``."""

    ref: str
    dataset_version: str
    split: str
    baseline: tuple[str, str]
    report_refs: tuple[tuple[str, str], ...]
    comparisons: Mapping[tuple[str, str], EvaluationComparison]
    profile_id: str | None = None


@dataclass(frozen=True)
class TaskDefinition:
    """Persisted, serializable task definition stored in the task root catalog."""

    task_id: str
    targets: tuple[ClassificationTarget, ...]
    current_dataset_version: str
    seed_program_id: str
    evaluation: EvaluationPolicy
    optimizer: GEPAConfig
    program_definition: ProgramDefinition | None = None
    profile_id: str | None = None
    contrast_library: ContrastLibrary | None = None
    schema_version: int = 1

    def __post_init__(self) -> None:
        _require_nonblank("task_id", self.task_id)
        _require_nonblank("current_dataset_version", self.current_dataset_version)
        _require_nonblank("seed_program_id", self.seed_program_id)
        if not self.targets or not all(isinstance(t, ClassificationTarget) for t in self.targets):
            raise ValueError("TaskDefinition.targets must be a nonempty tuple of ClassificationTarget")
        if not isinstance(self.evaluation, EvaluationPolicy):
            raise TypeError("TaskDefinition.evaluation must be an EvaluationPolicy")
        if not isinstance(self.optimizer, GEPAConfig):
            raise TypeError("TaskDefinition.optimizer must be a GEPAConfig")
        if self.program_definition is not None and not isinstance(
            self.program_definition, ProgramDefinition
        ):
            raise TypeError("TaskDefinition.program_definition must be ProgramDefinition or None")
        if self.profile_id is not None:
            _require_nonblank("profile_id", self.profile_id)
        if self.contrast_library is not None and not isinstance(
            self.contrast_library, ContrastLibrary
        ):
            raise TypeError("TaskDefinition.contrast_library must be ContrastLibrary or None")

    @property
    def definition_id(self) -> str | None:
        return (
            self.program_definition.definition_id
            if self.program_definition is not None
            else None
        )

    @property
    def feature_version(self) -> str | None:
        return (
            self.program_definition.feature_version
            if self.program_definition is not None
            else None
        )

    @property
    def label_versions(self) -> Mapping[str, str]:
        if self.program_definition is None:
            return {}
        return dict(self.program_definition.label_versions)

    @property
    def seed(self) -> int:
        return self.optimizer.seed


def _freeze_matrix(matrix: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    return {
        str(gold): {str(pred): float(score) for pred, score in row.items()}
        for gold, row in matrix.items()
    }


def _encode_feedback(provider: Any) -> Any:
    if provider is None or isinstance(provider, _FeedbackSpec):
        return provider
    if type(provider) is ClassificationFeedback:
        return _FeedbackSpec(kind="classification")
    if type(provider) is AnnotationFeedback:
        return _FeedbackSpec(kind="annotation")
    if type(provider) is ErrorCostFeedback:
        cfg: dict[str, Any] = {
            "matrix": _freeze_matrix(provider._matrix) if provider._matrix is not None else None,
            "matrices_by_target": (
                {
                    str(t): _freeze_matrix(m)
                    for t, m in provider._matrices_by_target.items()
                }
                if provider._matrices_by_target is not None
                else None
            ),
        }
        return _FeedbackSpec(kind="error_cost", config=cfg)
    if type(provider) is ContrastFeedback:
        retriever = provider.retriever
        if type(retriever) is LabelPairRetriever:
            encoded_retriever: Any = _FeedbackSpec(
                kind="label_pair", config={"max_groups": retriever.max_groups}
            )
        elif dataclasses.is_dataclass(retriever) and not isinstance(retriever, type):
            Codec().encode(retriever)
            encoded_retriever = retriever
        else:
            raise SerializationError(
                f"ContrastRetriever {type(retriever).__name__!r} cannot be safely serialized"
            )
        return _FeedbackSpec(
            kind="contrast",
            config={
                "retriever": encoded_retriever,
                "max_examples_per_group": provider.max_examples_per_group,
                "max_text_chars": provider.max_text_chars,
            },
        )
    if type(provider) is CompositeFeedback:
        return _FeedbackSpec(
            kind="composite",
            config={"providers": tuple(_encode_feedback(p) for p in provider.providers)},
        )
    if dataclasses.is_dataclass(provider) and not isinstance(provider, type):
        Codec().encode(provider)
        return provider
    raise SerializationError(
        f"FeedbackProvider {type(provider).__module__}.{type(provider).__qualname__} "
        "cannot be safely serialized; use built-in feedback providers or an allowlisted dataclass"
    )


def _decode_feedback(spec: Any) -> Any:
    if spec is None:
        return None
    if not isinstance(spec, _FeedbackSpec):
        return spec
    if spec.kind == "classification":
        return ClassificationFeedback()
    if spec.kind == "annotation":
        return AnnotationFeedback()
    if spec.kind == "error_cost":
        return ErrorCostFeedback(
            matrix=spec.config.get("matrix"),
            matrices_by_target=spec.config.get("matrices_by_target"),
        )
    if spec.kind == "label_pair":
        return LabelPairRetriever(max_groups=int(spec.config.get("max_groups", 2)))
    if spec.kind == "contrast":
        retriever = _decode_feedback(spec.config.get("retriever"))
        return ContrastFeedback(
            retriever=retriever,
            max_examples_per_group=int(spec.config.get("max_examples_per_group", 3)),
            max_text_chars=int(spec.config.get("max_text_chars", 300)),
        )
    if spec.kind == "composite":
        raw_providers = spec.config.get("providers", ())
        return CompositeFeedback([_decode_feedback(p) for p in raw_providers])
    raise StorageCorruptionError(f"Unknown persisted feedback spec kind {spec.kind!r}")


def _encode_evaluation_policy(policy: EvaluationPolicy) -> EvaluationPolicy:
    encoded = EvaluationPolicy(
        scorers=dict(policy.scorers),
        aggregator=policy.aggregator,
        objectives=tuple(policy.objectives),
        feedback=_encode_feedback(policy.feedback),
        additional_metrics=tuple(policy.additional_metrics),
    )
    # Fail fast during create_task if any scorer/aggregator/objective/metric is unserializable.
    Codec().encode(encoded)
    return encoded


def _decode_evaluation_policy(policy: EvaluationPolicy) -> EvaluationPolicy:
    return EvaluationPolicy(
        scorers=dict(policy.scorers),
        aggregator=policy.aggregator,
        objectives=tuple(policy.objectives),
        feedback=_decode_feedback(policy.feedback),
        additional_metrics=tuple(policy.additional_metrics),
    )


def _compute_request_key(payload: Mapping[str, Any]) -> str:
    encoded = Codec().encode(dict(payload))
    return hashlib.sha256(_canonical_json(encoded).encode("utf-8")).hexdigest()


def _deterministic_ref(prefix: str, *parts: Any) -> str:
    encoded = Codec().encode(parts)
    digest = hashlib.sha256(_canonical_json(encoded).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def _next_dataset_version(current: str, existing: Iterable[str]) -> str:
    existing_set = set(existing)
    match = _VERSION_SUFFIX_RE.match(current)
    if match:
        prefix, digits = match.group(1), match.group(2)
        num = int(digits) + 1
        while f"{prefix}{num}" in existing_set:
            num += 1
        return f"{prefix}{num}"
    num = 2
    while f"{current}-v{num}" in existing_set:
        num += 1
    return f"{current}-v{num}"


def _is_cancellation_exception(exc: Exception) -> bool:
    return (
        type(exc).__name__ == "ExecutionCancelled"
        or getattr(exc, "code", None) == "CANCELLED"
    )


def _safe_error_summary(exc: Exception, *, default_phase: str) -> dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "code": str(getattr(exc, "code", "EXECUTION")),
        "phase": str(getattr(exc, "phase", default_phase)),
        "candidate_id": getattr(exc, "candidate_id", None),
        "sample_id": getattr(exc, "sample_id", None),
        "request_id": getattr(exc, "request_id", None),
        "message": str(exc)[:500],
    }


def _check_training_eligibility(
    dataset: Dataset,
    targets: Sequence[ClassificationTarget],
) -> None:
    """Reject explicitly ineligible training rows (SUSPECT/IN_REVIEW/INVALID or insufficient input)."""
    target_names = {t.name for t in targets}
    for ex in dataset.train:
        sid = ex.get("sample_id")
        meta = ex.get("metadata")
        if not isinstance(meta, Mapping):
            continue
        if meta.get("input_sufficient") is False:
            raise DatasetValidationError(
                f"Training sample {sid!r} has input_sufficient=False and cannot enter training"
            )
        raw_trust = meta.get("trust_by_target")
        if isinstance(raw_trust, Mapping):
            for t_name in target_names:
                val = raw_trust.get(t_name)
                if val is None:
                    continue
                trust_str = val.value if isinstance(val, TrustStatus) else str(val)
                if trust_str in _INELIGIBLE_TRUST:
                    raise DatasetValidationError(
                        f"Training sample {sid!r} has ineligible trust {trust_str!r} "
                        f"for target {t_name!r}; apply reviews before optimizing"
                    )


def _update_contrast_library_for_next_train(
    library: ContrastLibrary | None,
    next_train: Sequence[dspy.Example],
    new_version: str,
) -> ContrastLibrary | None:
    if library is None:
        return None
    train_by_id = {ex["sample_id"]: ex for ex in next_train}
    kept_groups: list[ContrastGroup] = []
    changed = False
    for group in library.groups:
        if group.source != "train":
            kept_groups.append(group)
            continue
        refreshed: list[dspy.Example] = []
        complete = True
        for ex in group.examples:
            sid = ex.get("sample_id")
            if sid not in train_by_id:
                complete = False
                break
            updated_ex = _clone_example(train_by_id[sid])
            if updated_ex != ex:
                changed = True
            refreshed.append(updated_ex)
        if complete:
            kept_groups.append(
                ContrastGroup(
                    group_id=group.group_id,
                    target=group.target,
                    examples=tuple(refreshed),
                    source=group.source,
                    explanation=group.explanation,
                    tags=group.tags,
                )
            )
        else:
            changed = True
    if not changed:
        return library
    return ContrastLibrary(groups=tuple(kept_groups), version=new_version)


def _normalize_report_ref(
    ref: str | tuple[str, str],
) -> tuple[str, str | None]:
    if isinstance(ref, tuple):
        if len(ref) != 2:
            raise ValueError(f"report_ref tuple must have length 2, got {ref!r}")
        return _require_nonblank("run_id", ref[0]), _require_nonblank("candidate_id", ref[1])
    if isinstance(ref, str):
        _require_nonblank("report_ref", ref)
        return ref, None
    raise TypeError(f"report_ref must be str or (run_id, candidate_id) tuple, got {type(ref).__name__}")


def _extract_report_from_run(
    repo: Repository,
    raw_ref: str | tuple[str, str],
) -> tuple[EvaluationReport, tuple[PredictionRecord, ...], _RunMetadata | None, str]:
    """Resolve a report, its confirmed records, and run metadata from committed task state."""
    task_id = repo.task_id
    run_id_or_combined, explicit_cid = _normalize_report_ref(raw_ref)

    if explicit_cid is not None:
        run_id = run_id_or_combined
        candidate_id: str | None = explicit_cid
    elif run_id_or_combined in repo.root["results"] or run_id_or_combined in repo.root["runs"]:
        run_id = run_id_or_combined
        candidate_id = None
    elif ":" in run_id_or_combined:
        run_id, candidate_id = run_id_or_combined.rsplit(":", 1)
        _require_nonblank("run_id", run_id)
        _require_nonblank("candidate_id", candidate_id)
    else:
        raise ObjectNotFoundError(task_id, f"report:{raw_ref}")

    report: EvaluationReport | None = None
    if run_id in repo.root["results"]:
        res_obj = repo.get(repo.root["results"][run_id])
        if isinstance(res_obj, EvaluationReport):
            if candidate_id is not None and res_obj.candidate_id != candidate_id:
                raise ObjectNotFoundError(
                    task_id,
                    f"report:{run_id}:{candidate_id}",
                    f"Run {run_id!r} report belongs to candidate_id={res_obj.candidate_id!r}, not {candidate_id!r}",
                )
            report = res_obj
        elif isinstance(res_obj, OptimizationResult):
            reports_map = dict(res_obj.evaluation.reports)
            if candidate_id is None:
                if len(reports_map) == 1:
                    report = next(iter(reports_map.values()))
                else:
                    raise ValueError(
                        f"Run {run_id!r} contains multiple candidate reports; specify (run_id, candidate_id)"
                    )
            else:
                report = reports_map.get(candidate_id)
                if report is None:
                    raise ObjectNotFoundError(task_id, f"report:{run_id}:{candidate_id}")
        else:
            raise ValueError(f"Run {run_id!r} result ({type(res_obj).__name__}) does not contain evaluation reports")
    elif run_id in repo.root["runs"]:
        run_rec = repo.get(repo.root["runs"][run_id])
        partial = getattr(run_rec, "partial", None)
        completed = getattr(partial, "completed_reports", None) if partial is not None else None
        if not completed:
            raise ObjectNotFoundError(
                task_id,
                f"report:{run_id}:{candidate_id}",
                f"No confirmed evaluation reports available for run {run_id!r}",
            )
        by_cid = {rep.candidate_id: rep for rep in completed}
        if candidate_id is None:
            if len(by_cid) == 1:
                report = next(iter(by_cid.values()))
            else:
                raise ValueError(
                    f"Run {run_id!r} has multiple partial reports; specify (run_id, candidate_id)"
                )
        else:
            report = by_cid.get(candidate_id)
            if report is None:
                raise ObjectNotFoundError(task_id, f"report:{run_id}:{candidate_id}")
    else:
        raise ObjectNotFoundError(task_id, f"runs:{run_id}")

    if not isinstance(report, EvaluationReport):
        raise StorageCorruptionError(
            f"Resolved report for {raw_ref!r} has unexpected type {type(report).__name__}"
        )

    records_map = repo.root.get("records", {})
    raw_records = report.records
    if raw_records is None:
        rec_ref = records_map.get(f"{run_id}:{report.candidate_id}") or records_map.get(run_id)
        if rec_ref is None:
            raise ValueError(
                f"Confirmed prediction records are unavailable for report ({run_id!r}, {report.candidate_id!r})"
            )
        loaded_recs = repo.get(rec_ref)
        if not isinstance(loaded_recs, Sequence) or isinstance(loaded_recs, (str, bytes)):
            raise StorageCorruptionError(
                f"External prediction records for ({run_id!r}, {report.candidate_id!r}) must be a sequence"
            )
        raw_records = tuple(loaded_recs)
    else:
        raw_records = tuple(raw_records)

    meta: _RunMetadata | None = None
    meta_ref = repo.root.get("run_metadata", {}).get(run_id)
    if meta_ref is not None:
        loaded_meta = repo.get(meta_ref)
        if isinstance(loaded_meta, _RunMetadata):
            meta = loaded_meta

    canonical_source_ref = f"{report.run_id}:{report.candidate_id}"
    return report, raw_records, meta, canonical_source_ref


class ManagedTasks(ABC):
    """Mixin supplying persisted task lifecycle, run CAS/idempotency, and diagnostics APIs.

    Inherited by ``OptimizationEngine``. Defines no ``__init__``; expects the host
    class to expose ``storage``, ``factories``, ``task_lm``, ``reflection_lm``,
    ``runtime``, ``_context``, ``_execute``, and ``_evaluate``.
    """

    storage: TaskStorage | None
    factories: Any
    task_lm: Any
    reflection_lm: Any
    runtime: Any

    @abstractmethod
    def _context(self, control=None, *, replay=False, mode="evaluate"): ...

    @abstractmethod
    def _execute(self, task, context, *, mode, stop_condition=None, sample_sets=None,
                 seal_search=None, seal_report=None): ...

    @abstractmethod
    def _evaluate(self, targets, evaluation, dataset, context, *, program=None,
                  predictions=None, candidate_ref=None): ...

    def _require_storage(self) -> TaskStorage:
        storage = getattr(self, "storage", None)
        if storage is None:
            raise ValueError("TaskStorage is required for persisted task operations")
        return storage

    def _open_repo_at(
        self,
        task_id: str,
        *,
        expected_revision: int | None = None,
        require_idle: bool = False,
        commit_id: str | None = None,
    ) -> tuple[Repository, int]:
        storage = self._require_storage()
        latest_repo = Repository(storage, task_id)
        if latest_repo.revision == 0:
            raise TaskNotFoundError(task_id)
        if expected_revision is not None:
            if type(expected_revision) is not int or expected_revision < 1:
                raise ValueError("expected_revision must be a positive integer or None")
            if latest_repo.revision < expected_revision:
                raise RevisionConflictError(task_id, expected_revision, latest_repo.revision)
            if latest_repo.revision != expected_revision:
                if commit_id is None:
                    raise RevisionConflictError(task_id, expected_revision, latest_repo.revision)
                # Load exact historical revision so an idempotent commit_id retry reconstructs
                # identical bytes; non-matching retries fail CAS in repo.commit().
                repo = Repository(storage, task_id, revision=expected_revision)
                locked_rev = expected_revision
            else:
                repo = latest_repo
                locked_rev = latest_repo.revision
        elif commit_id is not None:
            existing_rev = storage.find_commit(task_id, commit_id)
            if existing_rev is not None and existing_rev >= 2:
                repo = Repository(storage, task_id, revision=existing_rev - 1)
                locked_rev = existing_rev - 1
            else:
                repo = latest_repo
                locked_rev = latest_repo.revision
        else:
            repo = latest_repo
            locked_rev = latest_repo.revision
        if require_idle and repo.root["active"] is not None:
            raise RevisionConflictError(
                task_id,
                locked_rev,
                repo.revision,
                f"Task {task_id!r} has active run {repo.root['active']!r}",
            )
        return repo, locked_rev

    def _load_definition(self, repo: Repository) -> TaskDefinition:
        def_ref = repo.root["definition"]
        if def_ref is None:
            raise StorageCorruptionError(f"Task {repo.task_id!r} is missing its TaskDefinition")
        defn = repo.get(def_ref)
        if not isinstance(defn, TaskDefinition):
            raise StorageCorruptionError(
                f"Task {repo.task_id!r} definition decoded to {type(defn).__name__}, expected TaskDefinition"
            )
        return defn

    def _restore_and_verify(
        self,
        asset: ProgramAsset,
        task_def: TaskDefinition,
        *,
        profile: Any = None,
    ) -> dspy.Module:
        effective_profile = profile if profile is not None else task_def.profile_id
        program = restore_program(
            asset,
            definition=task_def.program_definition,
            factories=getattr(self, "factories", None),
        )
        verify_program(
            program,
            asset=asset,
            profile=effective_profile,
            adapter=getattr(self, "task_adapter", None),
        )
        return program

    def _hydrate_search_result(
        self,
        repo: Repository,
        task_def: TaskDefinition,
        search_res: SearchResult,
        *,
        profile: Any = None,
    ) -> SearchResult:
        live_cands: list[SearchCandidate] = []
        for cand in search_res.candidates:
            program = cand.program
            if program is None and cand.program_id is not None:
                prog_ref = repo.root["programs"].get(cand.program_id)
                if prog_ref is None:
                    raise ObjectNotFoundError(repo.task_id, f"programs:{cand.program_id}")
                asset = repo.get(prog_ref)
                program = self._restore_and_verify(asset, task_def, profile=profile)
            live_cands.append(dataclasses.replace(cand, program=program))
        if search_res.validation_dataset_version is not None:
            search_res = dataclasses.replace(search_res, validation_records={
                c.candidate_id: validation.load_validation(repo, search_res, c.candidate_id)
                for c in live_cands
            })
        return dataclasses.replace(search_res, candidates=tuple(live_cands))

    def _hydrate_report_records(
        self,
        repo: Repository,
        run_id: str,
        report: EvaluationReport,
    ) -> EvaluationReport:
        if report.records is not None:
            return report
        records_map = repo.root.get("records", {})
        rec_ref = records_map.get(f"{run_id}:{report.candidate_id}") or records_map.get(run_id)
        if rec_ref is None:
            return report
        loaded = repo.get(rec_ref)
        return dataclasses.replace(report, records=tuple(loaded))

    def _build_evidence_sources(
        self,
        repo: Repository,
        plan: SampleSetPlan,
        *,
        dataset_version: str,
    ) -> tuple[EvidenceSource, ...]:
        sources: list[EvidenceSource] = []
        for raw_ref in plan.source_refs:
            report, records, meta, canonical_ref = _extract_report_from_run(repo, raw_ref)
            if report.dataset_version != dataset_version:
                raise ValueError(
                    f"Evidence report {canonical_ref!r} dataset_version={report.dataset_version!r} "
                    f"does not match target dataset_version={dataset_version!r}"
                )
            if report.split != plan.split:
                raise ValueError(
                    f"Evidence report {canonical_ref!r} split={report.split!r} "
                    f"does not match plan.split={plan.split!r}"
                )
            family_id = meta.family_id if meta is not None else DEFAULT_EVIDENCE_FAMILY_ID
            seen_ids = meta.seen_sample_ids if meta is not None else frozenset()
            sources.append(
                EvidenceSource(
                    report=report,
                    family_id=family_id,
                    records=records,
                    seen_sample_ids=seen_ids,
                    source_ref=canonical_ref,
                )
            )
        return tuple(sources)

    @staticmethod
    def _check_holdout(repo: Repository, definition: TaskDefinition, dataset: Dataset,
                       search_run_id: str | None) -> None:
        """Recheck the test rows against the actual search snapshot, not just today's train."""
        source = dataset
        if search_run_id is not None and search_run_id in repo.root["runs"]:
            run = repo.get(repo.root["runs"][search_run_id])
            if run.mode not in ("run", "search") or run.dataset_version not in repo.root["datasets"]:
                raise ValueError("candidate_ref does not identify a search snapshot")
            source = repo.get(repo.root["datasets"][run.dataset_version])
        # Imported predictions may have no locally registered search. In that
        # case only local split isolation is verifiable, not external training history.
        validate_dataset(
            dataclasses.replace(source, test=dataset.test),
            definition.targets, require_test=True, feature_version=definition.feature_version,
        )

    def _compute_seen_sample_ids(
        self,
        repo: Repository,
        program_asset: ProgramAsset,
        dataset: Dataset,
        split: str,
    ) -> frozenset[str]:
        if split != "train" or program_asset.search_run_id is None:
            return frozenset()
        search_run_ref = repo.root["runs"].get(program_asset.search_run_id)
        if search_run_ref is None:
            return frozenset()
        search_run = repo.get(search_run_ref)
        if not isinstance(search_run, RunRecord) or search_run.dataset_version is None:
            return frozenset()
        ds_ref = repo.root["datasets"].get(search_run.dataset_version)
        if ds_ref is None:
            return frozenset()
        search_ds = repo.get(ds_ref)
        if not isinstance(search_ds, Dataset):
            return frozenset()
        train_ids = {ex["sample_id"] for ex in search_ds.train if "sample_id" in ex}
        eval_ids = {ex["sample_id"] for ex in dataset.train if "sample_id" in ex}
        return frozenset(train_ids & eval_ids)

    def _fail_and_raise(self, context: Any, exc: Exception) -> Any:
        wrapped = context.fail(exc)
        if wrapped is exc:
            raise exc
        raise wrapped from exc

    def _check_or_fail(self, context: Any) -> None:
        try:
            context.check()
        except Exception as exc:  # noqa: BLE001 - runtime check raises engine-defined control errors
            self._fail_and_raise(context, exc)

    def _prepare_success(self, context: Any, *, committed: bool = False) -> None:
        prep = getattr(context, "prepare_success", None)
        if callable(prep):
            if committed:
                prep(committed=True)
            else:
                prep()
        elif not committed:
            context.check()

    def _commit_terminal_failure(
        self,
        *,
        storage: TaskStorage,
        task_id: str,
        cur_rev: int,
        run_id: str,
        mode: str,
        dataset_version: str,
        program_id: str | None,
        has_sample_sets: bool,
        request_key: str,
        locked_revision: int,
        sample_set_ref: str | None,
        diagnostic_ref: str | None,
        last_phase: str,
        sealed_search: SearchResult | None,
        sealed_reports: Sequence[EvaluationReport],
        wrapped_exc: Exception,
        context: Any,
    ) -> None:
        is_cancel = _is_cancellation_exception(wrapped_exc)
        status = "CANCELLED" if is_cancel else "FAILED"

        exc_partial = getattr(wrapped_exc, "partial", None)
        stats: RuntimeStatistics | None = None
        if exc_partial is not None and isinstance(
            getattr(exc_partial, "runtime_statistics", None), RuntimeStatistics
        ):
            stats = exc_partial.runtime_statistics
        else:
            stats_fn = getattr(context, "statistics", None)
            if callable(stats_fn):
                raw_stats = stats_fn()
                if isinstance(raw_stats, RuntimeStatistics):
                    stats = raw_stats

        partial_state = PartialRunState(
            search=sealed_search,
            completed_reports=tuple(sealed_reports),
            active_candidate_id=(
                getattr(exc_partial, "active_candidate_id", None)
                if exc_partial is not None
                else None
            ),
            completed_samples=(
                int(getattr(exc_partial, "completed_samples", 0))
                if exc_partial is not None
                else 0
            ),
            expected_samples=(
                getattr(exc_partial, "expected_samples", None)
                if exc_partial is not None
                else None
            ),
            runtime_statistics=stats,
        )
        failed_run = RunRecord(
            run_id=run_id,
            mode=mode,
            status=status,
            dataset_version=dataset_version,
            program_id=program_id,
            has_sample_sets=has_sample_sets,
            partial=partial_state,
            error=None if is_cancel else _safe_error_summary(wrapped_exc, default_phase=last_phase),
            request_key=request_key,
            revision=locked_revision,
            result_ref=None,
            sample_set_ref=sample_set_ref,
            diagnostic_ref=diagnostic_ref,
            stop_reason=(
                getattr(sealed_search.statistics, "stop_reason", None)
                if sealed_search is not None and getattr(sealed_search, "statistics", None) is not None
                else None
            ),
            phase=str(getattr(wrapped_exc, "phase", last_phase)),
        )
        # Reset to last committed revision so uncommitted mutations (results/programs/records)
        # staged before the failure are never published into the terminal failure root.
        clean_repo = Repository(storage, task_id, revision=cur_rev)
        clean_repo.root["runs"][run_id] = clean_repo.put(failed_run)
        clean_repo.root["active"] = None
        try:
            clean_repo.commit(cur_rev, commit_id=f"fail:{run_id}", run_id=run_id)
        except RevisionConflictError:
            # Another authority (e.g. scheduler mark_interrupted) already fenced this worker out.
            return

    # ------------------------------------------------------------------
    # Public persisted APIs
    # ------------------------------------------------------------------

    def create_task(
        self,
        task_id: str,
        task: ClassificationTask,
        *,
        definition: ProgramDefinition | None = None,
        profile: Any = None,
        commit_id: str | None = None,
    ) -> TaskView:
        """Create and persist a new task at revision 1 with seed program and initial dataset."""
        storage = self._require_storage()
        _require_nonblank("task_id", task_id)
        if not isinstance(task, ClassificationTask):
            raise TypeError(f"task must be a ClassificationTask, got {type(task).__name__}")
        if not isinstance(task.optimizer, GEPAConfig):
            raise TypeError(
                f"task.optimizer must be a GEPAConfig, got {type(task.optimizer).__name__}"
            )
        if definition is not None:
            if not isinstance(definition, ProgramDefinition):
                raise TypeError(
                    f"definition must be a ProgramDefinition or None, got {type(definition).__name__}"
                )
            if definition.targets != tuple(task.targets):
                raise AssetCompatibilityError(
                    "ProgramDefinition.targets must exactly match ClassificationTask.targets"
                )

        profile_id = _extract_profile_id(profile)

        # Validate scoring/objectives/aggregator and ensure evaluation policy is serializable.
        SampleEvaluator(task.targets, task.evaluation)
        persisted_evaluation = _encode_evaluation_policy(task.evaluation)

        dataset_version = task.dataset.version if task.dataset.version is not None else "v1"
        _require_nonblank("dataset.version", dataset_version)
        dataset = (
            task.dataset
            if task.dataset.version == dataset_version
            else Dataset(
                train=list(task.dataset.train),
                validation=list(task.dataset.validation),
                test=list(task.dataset.test) if task.dataset.test is not None else None,
                version=dataset_version,
                group_by=task.dataset.group_by,
            )
        )

        seed_program_id = "prog-seed"
        seed_asset = export_program(
            task.program,
            program_id=seed_program_id,
            definition=definition,
            profile=profile,
            search_run_id=None,
            candidate_id="0",
        )

        input_specs = (
            definition.spec.inputs
            if definition is not None and definition.spec is not None
            else None
        )
        validate_dataset(
            dataset,
            task.targets,
            require_test=False,
            program=task.program,
            input_specs=input_specs,
            contrast_library=task.contrast_library,
            objectives=task.evaluation.objectives,
            feature_version=definition.feature_version if definition is not None else None,
        )

        task_def = TaskDefinition(
            task_id=task_id,
            targets=tuple(task.targets),
            current_dataset_version=dataset_version,
            seed_program_id=seed_program_id,
            evaluation=persisted_evaluation,
            optimizer=task.optimizer,
            program_definition=definition,
            profile_id=profile_id,
            contrast_library=task.contrast_library,
        )

        repo = Repository(storage, task_id)
        # Always construct a fresh rev-1 root so expected_revision=0 CAS checks duplicates
        # and supports idempotent retries when the caller supplies the same commit_id.
        repo.root = empty_root()
        repo.root["definition"] = repo.put(task_def)
        repo.root["datasets"][dataset_version] = repo.put(dataset)
        repo.root["programs"][seed_program_id] = repo.put(seed_asset)

        effective_commit_id = (
            _require_nonblank("commit_id", commit_id)
            if commit_id is not None
            else f"create-{uuid.uuid4().hex}"
        )
        repo.commit(0, commit_id=effective_commit_id)
        return repo.view()

    def load_task(
        self,
        task_id: str,
        *,
        revision: int | None = None,
    ) -> TaskView:
        """Open a lazy, read-only, version-pinned TaskView without requiring any LM."""
        storage = self._require_storage()
        return _load_task(storage, task_id, revision=revision)

    def resolve_commit(
        self,
        task_id: str,
        commit_id: str,
    ) -> int | None:
        """Query storage for an unconfirmed ``commit_id`` and return its committed revision or None."""
        storage = self._require_storage()
        return _resolve_commit(storage, task_id, commit_id)

    def optimize(
        self,
        task_id: str,
        *,
        mode: Literal["search", "run"] = "search",
        baseline_program_id: str | None = None,
        expected_revision: int | None = None,
        stop_condition: Any = None,
        sample_plan: SampleSetPlan | None = None,
        control: Any = None,
        optimizer: GEPAConfig | None = None,
        profile: Any = None,
    ) -> SearchResult | OptimizationResult:
        """Run persisted GEPA search (``mode='search'``) or full search+test (``mode='run'``)."""
        storage = self._require_storage()
        _require_nonblank("task_id", task_id)
        if mode not in ("search", "run"):
            raise ValueError(f"mode must be 'search' or 'run', got {mode!r}")
        if sample_plan is not None and not isinstance(sample_plan, SampleSetPlan):
            raise TypeError(
                f"sample_plan must be SampleSetPlan or None, got {type(sample_plan).__name__}"
            )
        if sample_plan is not None and sample_plan.split == "validation":
            raise ValueError("Search validation evidence is only available via explicit diagnose()")
        # Keep pre-capture request hashes stable for historical retries.
        capture = getattr(self.runtime, "capture_search_predictions", False)
        capture_options = {"capture_search_predictions": True} if capture else {}
        if optimizer is not None and not isinstance(optimizer, GEPAConfig):
            raise TypeError(f"optimizer must be GEPAConfig or None, got {type(optimizer).__name__}")
        if baseline_program_id is not None:
            _require_nonblank("baseline_program_id", baseline_program_id)

        context = self._context(control=control, mode=mode)
        run_id = _require_nonblank("context.run_id", context.run_id)
        self._check_or_fail(context)

        repo = Repository(storage, task_id)
        if repo.revision == 0:
            raise TaskNotFoundError(task_id)

        # Idempotent queue redelivery check BEFORE checking revision/active/LMs.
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
            start_def = self._load_definition(start_repo)
            eff_prog_id = baseline_program_id or start_def.seed_program_id
            eff_opt = optimizer if optimizer is not None else start_def.optimizer
            eff_profile_id = (
                _extract_profile_id(profile) if profile is not None else start_def.profile_id
            )
            expected_key = _compute_request_key(
                {
                    "op": "optimize",
                    "mode": mode,
                    "dataset_version": start_def.current_dataset_version,
                    "baseline_program_id": eff_prog_id,
                    "optimizer": eff_opt,
                    "profile_id": eff_profile_id,
                    "sample_plan": sample_plan,
                    **capture_options,
                    "has_stop_condition": stop_condition is not None,
                }
            )
            if existing_run.request_key != expected_key:
                raise CommitConflictError(
                    task_id,
                    run_id,
                    f"Run {run_id!r} already exists with different request parameters",
                )
            if existing_run.status != "SUCCEEDED":
                raise CommitConflictError(
                    task_id,
                    run_id,
                    f"Run {run_id!r} already exists with status {existing_run.status!r}; "
                    "refusing duplicate execution to prevent double billing",
                )
            if run_id not in repo.root["results"]:
                raise StorageCorruptionError(
                    f"Succeeded run {run_id!r} is missing its committed result entry"
                )
            committed = repo.get(repo.root["results"][run_id])
            if isinstance(committed, SearchResult):
                hydrated: SearchResult | OptimizationResult = self._hydrate_search_result(
                    repo, start_def, committed, profile=profile
                )
            elif isinstance(committed, OptimizationResult):
                hydrated_search = self._hydrate_search_result(
                    repo, start_def, committed.search, profile=profile
                )
                hydrated_reports = {
                    cid: self._hydrate_report_records(repo, run_id, rep)
                    for cid, rep in committed.evaluation.reports.items()
                }
                hydrated = OptimizationResult(
                    search=hydrated_search,
                    evaluation=EvaluationResult(
                        reports=hydrated_reports,
                        comparisons=dict(committed.evaluation.comparisons),
                    ),
                    runtime_statistics=committed.runtime_statistics,
                )
            else:
                raise StorageCorruptionError(
                    f"Unexpected committed result type for run {run_id!r}: {type(committed).__name__}"
                )
            self._prepare_success(context, committed=True)
            context.finish()
            return hydrated

        # Fresh run validation and CAS lock check.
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

        if getattr(self, "task_lm", None) is None:
            raise ValueError("task_lm is required for optimize()")
        if getattr(self, "reflection_lm", None) is None:
            raise ValueError("reflection_lm is required for optimize()")

        task_def = self._load_definition(repo)
        dataset_version = task_def.current_dataset_version
        ds_ref = repo.root["datasets"].get(dataset_version)
        if ds_ref is None:
            raise ObjectNotFoundError(task_id, f"datasets:{dataset_version}")
        dataset: Dataset = repo.get(ds_ref)

        effective_program_id = baseline_program_id or task_def.seed_program_id
        prog_ref = repo.root["programs"].get(effective_program_id)
        if prog_ref is None:
            raise ObjectNotFoundError(task_id, f"programs:{effective_program_id}")
        baseline_asset: ProgramAsset = repo.get(prog_ref)
        if not isinstance(baseline_asset, ProgramAsset):
            raise StorageCorruptionError(
                f"Program {effective_program_id!r} decoded to {type(baseline_asset).__name__}"
            )

        effective_profile_id = (
            _extract_profile_id(profile) if profile is not None else task_def.profile_id
        )
        context.profile_id = effective_profile_id
        baseline_program = self._restore_and_verify(baseline_asset, task_def, profile=profile)

        evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
        SampleEvaluator(task_def.targets, evaluation_policy)
        effective_optimizer = optimizer if optimizer is not None else task_def.optimizer

        input_specs = (
            task_def.program_definition.spec.inputs
            if task_def.program_definition is not None
            and task_def.program_definition.spec is not None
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

        # Precompute sample sets during VALIDATING before reserving / calling models.
        published_sample_set: SampleSetResult | None = None
        summary_sample_set: SampleSetResult | None = None
        published_diag: DiagnosticReport | None = None
        sample_set_ref: str | None = None
        diagnostic_ref: str | None = None
        if sample_plan is not None:
            diag_ds = dataset.partition(sample_plan.split)
            evidence_sources = self._build_evidence_sources(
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
            published_sample_set = dataclasses.replace(diag_report.sample_sets, ref=sample_set_ref)
            summary_sample_set = dataclasses.replace(published_sample_set, members=None)
            published_diag = dataclasses.replace(diag_report, sample_sets=published_sample_set)

        request_key = _compute_request_key(
            {
                "op": "optimize",
                "mode": mode,
                "dataset_version": dataset_version,
                "baseline_program_id": effective_program_id,
                "optimizer": effective_optimizer,
                "profile_id": effective_profile_id,
                "sample_plan": sample_plan,
                **capture_options,
                "has_stop_condition": stop_condition is not None,
            }
        )

        self._check_or_fail(context)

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
        repo.root.setdefault("run_metadata", {})[run_id] = repo.put(
            _RunMetadata(
                run_id=run_id,
                family_id=DEFAULT_EVIDENCE_FAMILY_ID,
                dataset_version=dataset_version,
                split="test" if mode == "run" else "validation",
                program_id=effective_program_id,
                profile_id=effective_profile_id,
            )
        )
        reserve_commit_id = f"reserve:{run_id}:{uuid.uuid4().hex}"
        cur_rev = repo.commit(locked_revision, commit_id=reserve_commit_id, run_id=run_id)

        last_phase = "VALIDATING"
        sample_sets_committed = False
        sealed_search: SearchResult | None = None
        sealed_reports: list[EvaluationReport] = []

        try:
            context.check()

            # Commit 1b (optional): Publish sample sets before exiting VALIDATING.
            if published_sample_set is not None and published_diag is not None and sample_set_ref is not None:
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
                cur_rev = repo.commit(
                    cur_rev, commit_id=f"{run_id}:sample_sets", run_id=run_id
                )
                sample_sets_committed = True
                context.check()

            last_phase = "SEARCHING"

            def _seal_search(search_res: SearchResult) -> SearchResult:
                nonlocal cur_rev, sealed_search, last_phase
                if capture:
                    validation.stage_validation(repo, search_res, dataset, run_id)
                live_cands: list[SearchCandidate] = []
                stripped_cands: list[SearchCandidate] = []
                for cand in search_res.candidates:
                    _validate_candidate_id(cand.candidate_id)
                    if cand.program is None:
                        raise AssetError(
                            f"SearchCandidate {cand.candidate_id!r} has no live program to export"
                        )
                    pid = f"prog:{run_id}:{cand.candidate_id}"
                    asset = export_program(
                        cand.program,
                        program_id=pid,
                        definition=task_def.program_definition,
                        profile=effective_profile_id,
                        search_run_id=run_id,
                        candidate_id=cand.candidate_id,
                    )
                    repo.root["programs"][pid] = repo.put(asset)
                    live_cands.append(dataclasses.replace(cand, program_id=pid))
                    stripped_cands.append(
                        dataclasses.replace(cand, program=None, program_id=pid)
                    )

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
                partial_state = PartialRunState(
                    search=stripped_search,
                    completed_reports=(),
                    runtime_statistics=stripped_search.runtime_statistics,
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
                cur_rev = repo.commit(
                    cur_rev, commit_id=f"seal-search:{run_id}", run_id=run_id
                )
                sealed_search = stripped_search
                last_phase = next_phase
                return live_search

            def _seal_report(report: EvaluationReport) -> None:
                nonlocal cur_rev
                _validate_candidate_id(report.candidate_id)
                records_sec = repo.root.setdefault("records", {})
                if report.records is not None:
                    records_sec[f"{run_id}:{report.candidate_id}"] = repo.put(
                        tuple(report.records)
                    )
                stripped_report = dataclasses.replace(report, records=None)
                updated_reports = (*sealed_reports, stripped_report)
                partial_state = PartialRunState(
                    search=sealed_search,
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

            runtime_task = ClassificationTask(
                program=baseline_program,
                targets=task_def.targets,
                dataset=dataset,
                evaluation=evaluation_policy,
                optimizer=effective_optimizer,
                contrast_library=task_def.contrast_library,
            )

            result = self._execute(
                runtime_task,
                context,
                mode=mode,
                stop_condition=stop_condition,
                sample_sets=summary_sample_set,
                seal_search=_seal_search,
                seal_report=_seal_report,
            )

            # Final cancellation gate before committing SUCCEEDED.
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
                    if rep.records is not None and rec_key not in records_sec:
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
            self._prepare_success(context)
            cur_rev = repo.commit(cur_rev, commit_id=f"finish:{run_id}", run_id=run_id)
        except CommitUnconfirmed:
            raise
        except RevisionConflictError:
            raise
        except Exception as exc:
            wrapped = context.fail(exc)
            self._commit_terminal_failure(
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
                sealed_reports=sealed_reports,
                wrapped_exc=wrapped,
                context=context,
            )
            if wrapped is exc:
                raise
            raise wrapped from exc

        context.finish()
        return returned_result

    def evaluate_program(
        self,
        task_id: str,
        *,
        program_id: str,
        split: str,
        dataset_version: str | None = None,
        expected_revision: int | None = None,
        family_id: str | None = None,
        profile: Any = None,
        control: Any = None,
    ) -> EvaluationReport:
        """Restore a persisted program asset, evaluate it on a dataset split, and commit history."""
        storage = self._require_storage()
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

        context = self._context(control=control, replay=False)
        run_id = _require_nonblank("context.run_id", context.run_id)
        self._check_or_fail(context)

        repo = Repository(storage, task_id)
        if repo.revision == 0:
            raise TaskNotFoundError(task_id)

        # Idempotent retry check before revision/active/LM checks.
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
            start_def = self._load_definition(start_repo)
            eff_ds_ver = dataset_version or start_def.current_dataset_version
            eff_prof_id = (
                _extract_profile_id(profile) if profile is not None else start_def.profile_id
            )
            expected_key = _compute_request_key(
                {
                    "op": "evaluate",
                    "dataset_version": eff_ds_ver,
                    "split": split,
                    "program_id": program_id,
                    "family_id": resolved_family_id,
                    "profile_id": eff_prof_id,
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
            hydrated_report = self._hydrate_report_records(repo, run_id, committed_report)
            self._prepare_success(context, committed=True)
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

        if getattr(self, "task_lm", None) is None:
            raise ValueError("task_lm is required for evaluate_program()")

        task_def = self._load_definition(repo)
        effective_ds_ver = dataset_version or task_def.current_dataset_version
        ds_ref = repo.root["datasets"].get(effective_ds_ver)
        if ds_ref is None:
            raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
        dataset: Dataset = repo.get(ds_ref)
        eval_ds = dataset.partition(split)

        prog_ref = repo.root["programs"].get(program_id)
        if prog_ref is None:
            raise ObjectNotFoundError(task_id, f"programs:{program_id}")
        program_asset: ProgramAsset = repo.get(prog_ref)
        if not isinstance(program_asset, ProgramAsset):
            raise StorageCorruptionError(
                f"Program {program_id!r} decoded to {type(program_asset).__name__}"
            )

        effective_profile_id = (
            _extract_profile_id(profile) if profile is not None else task_def.profile_id
        )
        context.profile_id = effective_profile_id
        if split == "test":
            self._check_holdout(repo, task_def, dataset, program_asset.search_run_id)
        program = self._restore_and_verify(program_asset, task_def, profile=profile)
        evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
        SampleEvaluator(task_def.targets, evaluation_policy)

        input_specs = (
            task_def.program_definition.spec.inputs
            if task_def.program_definition is not None
            and task_def.program_definition.spec is not None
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
            program_asset.search_run_id,
            _validate_candidate_id(program_asset.candidate_id),
        )
        seen_ids = self._compute_seen_sample_ids(repo, program_asset, dataset, split)
        request_key = _compute_request_key(
            {
                "op": "evaluate",
                "dataset_version": effective_ds_ver,
                "split": split,
                "program_id": program_id,
                "family_id": resolved_family_id,
                "profile_id": effective_profile_id,
            }
        )

        self._check_or_fail(context)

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
                profile_id=effective_profile_id,
                seen_sample_ids=seen_ids,
            )
        )
        reserve_commit_id = f"reserve:{run_id}:{uuid.uuid4().hex}"
        cur_rev = repo.commit(locked_revision, commit_id=reserve_commit_id, run_id=run_id)

        try:
            context.check()
            report = self._evaluate(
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
            self._prepare_success(context)
            cur_rev = repo.commit(cur_rev, commit_id=f"finish:{run_id}", run_id=run_id)
        except CommitUnconfirmed:
            raise
        except RevisionConflictError:
            raise
        except Exception as exc:
            wrapped = context.fail(exc)
            self._commit_terminal_failure(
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
        self,
        task_id: str,
        *,
        predictions: Iterable[PredictionInput],
        split: str,
        dataset_version: str | None = None,
        candidate_ref: tuple[str, str] | None = None,
        expected_revision: int | None = None,
        family_id: str | None = None,
        profile: Any = None,
        control: Any = None,
    ) -> EvaluationReport:
        """Offline-replay and score pre-existing predictions without requiring any LM."""
        storage = self._require_storage()
        _require_nonblank("task_id", task_id)
        _require_nonblank("split", split)
        if dataset_version is not None:
            _require_nonblank("dataset_version", dataset_version)
        candidate_ref = _validate_candidate_ref(candidate_ref)
        resolved_family_id = (
            _require_nonblank("family_id", family_id)
            if family_id is not None
            else DEFAULT_EVIDENCE_FAMILY_ID
        )
        pred_tuple = tuple(predictions)

        context = self._context(control=control, replay=True)
        run_id = _require_nonblank("context.run_id", context.run_id)
        self._check_or_fail(context)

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
            start_def = self._load_definition(start_repo)
            eff_ds_ver = dataset_version or start_def.current_dataset_version
            eff_prof_id = (
                _extract_profile_id(profile) if profile is not None else start_def.profile_id
            )
            expected_key = _compute_request_key(
                {
                    "op": "replay",
                    "dataset_version": eff_ds_ver,
                    "split": split,
                    "candidate_ref": candidate_ref,
                    "family_id": resolved_family_id,
                    "profile_id": eff_prof_id,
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
            hydrated_report = self._hydrate_report_records(repo, run_id, committed_report)
            self._prepare_success(context, committed=True)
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

        task_def = self._load_definition(repo)
        effective_ds_ver = dataset_version or task_def.current_dataset_version
        ds_ref = repo.root["datasets"].get(effective_ds_ver)
        if ds_ref is None:
            raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
        dataset: Dataset = repo.get(ds_ref)
        eval_ds = dataset.partition(split)

        effective_profile_id = (
            _extract_profile_id(profile) if profile is not None else task_def.profile_id
        )
        context.profile_id = effective_profile_id
        evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
        SampleEvaluator(task_def.targets, evaluation_policy)

        if split == "test":
            self._check_holdout(repo, task_def, dataset, candidate_ref[0] if candidate_ref else None)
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
                "profile_id": effective_profile_id,
                "predictions": pred_tuple,
            }
        )

        self._check_or_fail(context)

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
                profile_id=effective_profile_id,
            )
        )
        reserve_commit_id = f"reserve:{run_id}:{uuid.uuid4().hex}"
        cur_rev = repo.commit(locked_revision, commit_id=reserve_commit_id, run_id=run_id)

        try:
            context.check()
            report = self._evaluate(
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
            self._prepare_success(context)
            cur_rev = repo.commit(cur_rev, commit_id=f"finish:{run_id}", run_id=run_id)
        except CommitUnconfirmed:
            raise
        except RevisionConflictError:
            raise
        except Exception as exc:
            wrapped = context.fail(exc)
            self._commit_terminal_failure(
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
        self,
        task_id: str,
        *,
        report_refs: Sequence[str | tuple[str, str]],
        baseline_ref: str | tuple[str, str] | None = None,
        expected_revision: int | None = None,
        comparison_ref: str | None = None,
        commit_id: str | None = None,
    ) -> ComparisonSummary:
        """Align and compare persisted evaluation reports across runs and commit a summary."""
        _require_nonblank("task_id", task_id)
        if not report_refs:
            raise ValueError("report_refs must be a non-empty sequence")
        if comparison_ref is not None:
            _require_nonblank("comparison_ref", comparison_ref)

        repo, locked_revision = self._open_repo_at(
            task_id,
            expected_revision=expected_revision,
            require_idle=True,
            commit_id=commit_id,
        )
        task_def = self._load_definition(repo)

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
        base_profile_id = base_meta.profile_id if base_meta is not None else None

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

            cand_profile_id = cand_meta.profile_id if cand_meta is not None else None
            if (
                base_profile_id is not None
                and cand_profile_id is not None
                and cand_profile_id != base_profile_id
            ):
                raise ValueError(
                    f"Incompatible execution profile between baseline ({base_profile_id!r}) "
                    f"and candidate {cand_key!r} ({cand_profile_id!r})"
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
            profile_id=base_profile_id,
        )

        comparisons_sec = repo.root.setdefault("comparisons", {})
        obj_ref = repo.put(summary)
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
        repo.commit(locked_revision, commit_id=effective_commit_id)
        return summary

    def diagnose(
        self,
        task_id: str,
        *,
        plan: SampleSetPlan,
        dataset_version: str | None = None,
        expected_revision: int | None = None,
        ref: str | None = None,
        commit_id: str | None = None,
    ) -> DiagnosticReport:
        """Run offline diagnostics over persisted development reports and publish sample sets."""
        _require_nonblank("task_id", task_id)
        if not isinstance(plan, SampleSetPlan):
            raise TypeError(f"plan must be a SampleSetPlan, got {type(plan).__name__}")
        if dataset_version is not None:
            _require_nonblank("dataset_version", dataset_version)
        if ref is not None:
            _require_nonblank("ref", ref)

        repo, locked_revision = self._open_repo_at(
            task_id,
            expected_revision=expected_revision,
            require_idle=True,
            commit_id=commit_id,
        )
        task_def = self._load_definition(repo)
        effective_ds_ver = dataset_version or task_def.current_dataset_version
        ds_ref = repo.root["datasets"].get(effective_ds_ver)
        if ds_ref is None:
            raise ObjectNotFoundError(task_id, f"datasets:{effective_ds_ver}")
        dataset: Dataset = repo.get(ds_ref)
        eval_ds = dataset.partition(plan.split)

        sources: tuple[EvidenceSource | SearchEvidence, ...]
        if plan.split == "validation":
            sources = tuple(
                validation.search_evidence(repo, ref, effective_ds_ver) for ref in plan.source_refs
            )
        else:
            sources = self._build_evidence_sources(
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

        ss_obj_ref = repo.put(published_sample_set)
        diag_obj_ref = repo.put(published_diag)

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
        repo.commit(locked_revision, commit_id=effective_commit_id)
        return published_diag

    def apply_reviews(
        self,
        task_id: str,
        *,
        sample_set_ref: str | None = None,
        decisions: Sequence[ReviewDecision],
        expected_revision: int | None = None,
        new_version: str | None = None,
        commit_id: str | None = None,
    ) -> TaskView:
        """Apply human review decisions, isolate pending rows/groups, and commit a new snapshot."""
        _require_nonblank("task_id", task_id)
        if sample_set_ref is not None:
            _require_nonblank("sample_set_ref", sample_set_ref)
        if new_version is not None:
            _require_nonblank("new_version", new_version)

        repo, locked_revision = self._open_repo_at(
            task_id,
            expected_revision=expected_revision,
            require_idle=True,
            commit_id=commit_id,
        )
        task_def = self._load_definition(repo)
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
            return repo.view()

        next_library = _update_contrast_library_for_next_train(
            task_def.contrast_library, next_dataset.train, candidate_version
        )
        input_specs = (
            task_def.program_definition.spec.inputs
            if task_def.program_definition is not None
            and task_def.program_definition.spec is not None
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
        repo.root["datasets"][candidate_version] = repo.put(next_dataset)
        repo.root["definition"] = repo.put(updated_def)
        effective_commit_id = (
            _require_nonblank("commit_id", commit_id)
            if commit_id is not None
            else f"apply-reviews:{candidate_version}:{locked_revision}"
        )
        repo.commit(locked_revision, commit_id=effective_commit_id)
        return repo.view()

    def add_samples(
        self,
        task_id: str,
        *,
        examples: Sequence[dspy.Example],
        split: str = "train",
        expected_revision: int | None = None,
        new_version: str | None = None,
        label_versions: Mapping[str, str] | None = None,
        commit_id: str | None = None,
    ) -> TaskView:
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

        repo, locked_revision = self._open_repo_at(
            task_id,
            expected_revision=expected_revision,
            require_idle=True,
            commit_id=commit_id,
        )
        task_def = self._load_definition(repo)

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
            task_def.program_definition.spec.inputs
            if task_def.program_definition is not None
            and task_def.program_definition.spec is not None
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
        repo.root["datasets"][candidate_version] = repo.put(next_dataset)
        repo.root["definition"] = repo.put(updated_def)
        effective_commit_id = (
            _require_nonblank("commit_id", commit_id)
            if commit_id is not None
            else f"add-samples:{candidate_version}:{locked_revision}"
        )
        repo.commit(locked_revision, commit_id=effective_commit_id)
        return repo.view()

    def mark_interrupted(
        self,
        task_id: str,
        run_id: str,
        *,
        expected_revision: int,
        authorized_by: str | None = None,
        lease_revoked: bool = False,
        reason: str | None = None,
        commit_id: str | None = None,
    ) -> TaskView:
        """Mark a lost active run as INTERRUPTED and release the task lock.

        Requires explicit application authorization proving the stale worker's
        lease expired and write permission was revoked (``lease_revoked=True``
        and a nonblank ``authorized_by`` authority identifier).
        """
        storage = self._require_storage()
        _require_nonblank("task_id", task_id)
        _require_nonblank("run_id", run_id)
        if type(expected_revision) is not int or expected_revision < 1:
            raise ValueError("expected_revision must be a positive integer")
        if lease_revoked is not True or type(authorized_by) is not str or not authorized_by.strip():
            raise AccessDeniedError(
                "mark_interrupted requires explicit application authorization "
                "(lease_revoked=True and nonblank authorized_by)"
            )
        if reason is not None:
            _require_nonblank("reason", reason)

        latest_repo = Repository(storage, task_id)
        if latest_repo.revision == 0:
            raise TaskNotFoundError(task_id)

        # Load the exact state at expected_revision so idempotent commit_id retries can
        # reconstruct identical bytes, while stale callers without matching commit_id fail CAS.
        if latest_repo.revision < expected_revision:
            raise RevisionConflictError(task_id, expected_revision, latest_repo.revision)
        if latest_repo.revision != expected_revision and commit_id is None:
            raise RevisionConflictError(task_id, expected_revision, latest_repo.revision)

        repo = (
            latest_repo
            if latest_repo.revision == expected_revision
            else Repository(storage, task_id, revision=expected_revision)
        )

        if repo.root["active"] != run_id:
            raise ValueError(
                f"Run {run_id!r} is not the active run at revision {expected_revision} "
                f"(active={repo.root['active']!r})"
            )
        run_ref = repo.root["runs"].get(run_id)
        if run_ref is None:
            raise ObjectNotFoundError(task_id, f"runs:{run_id}")
        existing_run: RunRecord = repo.get(run_ref)
        if existing_run.status != "RUNNING":
            raise ValueError(
                f"Cannot mark run {run_id!r} interrupted: status is already {existing_run.status!r}"
            )

        interrupted_run = dataclasses.replace(
            existing_run,
            status="INTERRUPTED",
            result_ref=None,
            error={
                "code": "INTERRUPTED",
                "authorized_by": authorized_by.strip(),
                "reason": reason or "worker lease expired and revoked",
            },
            phase="INTERRUPTED",
        )
        repo.root["runs"][run_id] = repo.put(interrupted_run)
        repo.root["active"] = None

        effective_commit_id = (
            _require_nonblank("commit_id", commit_id)
            if commit_id is not None
            else f"interrupt-{uuid.uuid4().hex}"
        )
        repo.commit(expected_revision, commit_id=effective_commit_id, run_id=run_id)
        return repo.view()
