"""Read-only version-pinned task views, run records, and paginated queries."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import dspy

from sprint.engine._contracts import Dataset, GEPAConfig, ModelProfile, Program
from sprint.engine._persistence import (
    Codec,
    decode_object_envelope,
    decode_root_envelope,
    freeze_root,
    paginate_items,
    resolve_commit,
)
from sprint.engine.results import OptimizationResult, SearchResult
from sprint.engine.storage import (
    AccessDeniedError,
    CommitConflictError,
    CommitUnconfirmed,
    CursorError,
    ObjectNotFoundError,
    RevisionConflictError,
    SerializationError,
    StorageCorruptionError,
    StorageError,
    TaskNotFoundError,
    TaskStorage,
)

__all__ = [
    "AccessDeniedError",
    "CommitConflictError",
    "CommitUnconfirmed",
    "CursorError",
    "DatasetSummary",
    "ObjectNotFoundError",
    "Page",
    "ResultView",
    "RevisionConflictError",
    "RunRecord",
    "SamplePage",
    "SampleSetPage",
    "SampleSetSummary",
    "SerializationError",
    "StorageCorruptionError",
    "StorageError",
    "Task",
    "TaskDatasets",
    "TaskDiagnostics",
    "TaskModels",
    "TaskNotFoundError",
    "TaskPrograms",
    "TaskResults",
    "TaskRuns",
    "TaskSamples",
    "TaskSpecs",
    "load_task",
    "resolve_commit",
]

def _require_nonblank(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


@dataclass(frozen=True)
class RunRecord:
    """Immutable metadata record for one engine execution under a task.

    Core fields:
        run_id: Unique execution identifier within the task.
        mode: Execution mode (e.g. ``"search"``, ``"run"``, ``"evaluate"``,
            ``"replay"``, ``"diagnose"``, ``"compare"``).
        status: Lifecycle status (e.g. ``"RUNNING"``, ``"SUCCEEDED"``,
            ``"FAILED"``, ``"CANCELLED"``, ``"INTERRUPTED"``).
        dataset_version: Pinned dataset snapshot version used by this run, or ``None``.
        program_id: Baseline or evaluated program asset identifier, if applicable.
        has_sample_sets: Whether this run published a queryable sample set.
        partial: Confirmed partial artifacts on failure or cancellation, never
            surfaced through ``task.results.get(run_id)``.
        error: Structured error summary on failure/interruption, if any.
        request_key: Stable idempotency key for deduplicating retried run submissions.

    Optional metadata fields (all default to ``None``):
        revision: Task revision locked at run start.
        result_ref: Reference key in ``root["results"]`` when succeeded.
        sample_set_ref: Reference key in ``root["samples"]`` when sample sets exist.
        diagnostic_ref: Reference key in ``root["diagnostics"]`` when diagnostics exist.
        stop_reason: Search stop reason (e.g. ``"BUDGET"``, ``"CONDITION"``, ``"REQUESTED"``).
        phase: Last confirmed execution phase.
    """

    run_id: str
    mode: str
    status: str
    dataset_version: str | None
    program_id: str | None = None
    has_sample_sets: bool = False
    partial: Any = None
    error: Any = None
    request_key: str | None = None
    revision: int | None = None
    result_ref: str | None = None
    sample_set_ref: str | None = None
    diagnostic_ref: str | None = None
    stop_reason: str | None = None
    phase: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a nonblank string")
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise ValueError("mode must be a nonblank string")
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("status must be a nonblank string")
        if not isinstance(self.has_sample_sets, bool):
            raise TypeError("has_sample_sets must be a bool")


@dataclass(frozen=True)
class Page[T]:
    """Cursor-paginated slice of items pinned to a specific task revision and query."""

    items: tuple[T, ...]
    next_cursor: str | None = None
    total_count: int | None = None

    @property
    def has_more(self) -> bool:
        return self.next_cursor is not None


@dataclass(frozen=True)
class DatasetSummary:
    """Summary metadata for a registered dataset snapshot version."""

    version: str
    train_count: int
    validation_count: int
    test_count: int | None
    splits: tuple[str, ...]
    group_by: tuple[str, ...]


@dataclass(frozen=True)
class SampleSetSummary:
    """Version summary for a published sample set without materializing all members."""

    ref: str
    snapshot_ref: str
    split: str
    policy_version: str
    source_refs: tuple[str, ...]
    counts: Mapping[tuple[str, str], int]
    unique_samples: int
    coverage: Mapping[tuple[str, str], tuple[int, int]]
    unavailable_checks: tuple[str, ...]


SamplePage = Page[Any]
SampleSetPage = Page[SampleSetSummary]


def _read_and_validate_object(
    storage: TaskStorage,
    task_id: str,
    ref: str,
    *,
    codec: Codec,
) -> Any:
    try:
        raw = storage.read_object(task_id, ref)
    except ObjectNotFoundError:
        raise
    except LookupError as exc:
        raise ObjectNotFoundError(task_id, ref) from exc
    return decode_object_envelope(task_id, ref, raw, codec=codec)


def _infer_result_mode(value: Any) -> str:
    if isinstance(value, OptimizationResult):
        return "run"
    if isinstance(value, SearchResult):
        return "search"
    if hasattr(value, "candidate_id") and hasattr(value, "total_count"):
        return "evaluate"
    return "custom"


def _extract_reports_map(reports: Any) -> dict[str, Any]:
    if isinstance(reports, Mapping):
        return dict(reports)
    if isinstance(reports, Sequence) and not isinstance(reports, (str, bytes)):
        out: dict[str, Any] = {}
        for report in reports:
            cid = getattr(report, "candidate_id", None)
            if type(cid) is not str or not cid:
                raise StorageCorruptionError("EvaluationReport in sequence is missing candidate_id")
            if cid in out:
                raise StorageCorruptionError(f"Duplicate EvaluationReport for candidate_id={cid!r}")
            out[cid] = report
        return out
    raise StorageCorruptionError("Unexpected reports container in EvaluationResult")


class ResultView:
    """Read-only view of a committed run result with paginated detail access.

    Exposes mode-specific accessors (:attr:`search`, :attr:`evaluation`,
    :attr:`report`, :attr:`reports`, :attr:`comparisons`, :attr:`sample_sets`),
    delegates unknown attributes to the underlying typed result (:attr:`value`),
    and provides cursor-paginated detail views (:meth:`records`,
    :meth:`candidates_page`, :meth:`iterations_page`, :meth:`reports_page`).
    """

    def __init__(
        self,
        *,
        run_id: str,
        value: Any,
        task_id: str,
        revision: int,
        storage: TaskStorage,
        codec: Codec,
        external_records_refs: Mapping[str, str],
        validation_refs: Mapping[str, str] | None = None,
    ) -> None:
        self._run_id = run_id
        self._mode = _infer_result_mode(value)
        self._value = value
        self._task_id = task_id
        self._revision = revision
        self._storage = storage
        self._codec = codec
        self._external_records_refs = external_records_refs
        self._validation_refs = validation_refs or {}

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def value(self) -> Any:
        return self._value

    @property
    def search(self) -> SearchResult | None:
        if isinstance(self._value, SearchResult):
            return self._value
        if isinstance(self._value, OptimizationResult):
            return self._value.search
        return None

    @property
    def evaluation(self) -> Any:
        if isinstance(self._value, OptimizationResult):
            return self._value.evaluation
        return None

    @property
    def report(self) -> Any:
        if self._mode == "evaluate":
            return self._value
        return None

    @property
    def reports(self) -> Mapping[str, Any]:
        if isinstance(self._value, OptimizationResult):
            return _extract_reports_map(self._value.evaluation.reports)
        if self._mode == "evaluate":
            cid = getattr(self._value, "candidate_id", "0")
            return {cid: self._value}
        return {}

    @property
    def comparisons(self) -> Any:
        if isinstance(self._value, OptimizationResult):
            return self._value.evaluation.comparisons
        return {}

    @property
    def sample_sets(self) -> Any:
        return getattr(self._value, "sample_sets", None)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._value, name)

    def __repr__(self) -> str:
        return f"ResultView(run_id={self._run_id!r}, mode={self._mode!r}, revision={self._revision})"

    def _load_external_records(self, candidate_id: str | None) -> Sequence[Any] | None:
        candidate_keys: list[str] = []
        if candidate_id is not None:
            candidate_keys.append(f"{self._run_id}:{candidate_id}")
        candidate_keys.append(self._run_id)
        for key in candidate_keys:
            ref = self._external_records_refs.get(key)
            if ref is not None:
                loaded = _read_and_validate_object(
                    self._storage, self._task_id, ref, codec=self._codec
                )
                if not isinstance(loaded, Sequence) or isinstance(loaded, (str, bytes)):
                    raise StorageCorruptionError(
                        f"External prediction records for {key!r} must be a sequence"
                    )
                return loaded
        return None

    def records(
        self,
        *,
        candidate_id: str | None = None,
        source: str = "evaluation",
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[Any]:
        """Return a cursor-paginated slice of prediction records for this result."""
        if candidate_id is not None:
            _require_nonblank("candidate_id", candidate_id)

        resolved_cid: str | None
        raw_records: Sequence[Any] | None

        if source == "search":
            if candidate_id is None:
                raise ValueError("candidate_id is required for search validation records")
            resolved_cid = candidate_id
            ref = self._validation_refs.get(f"{self._run_id}:{candidate_id}")
            search = self.search
            if not ref or search is None or not any(
                c.candidate_id == candidate_id for c in search.candidates
            ):
                raise ObjectNotFoundError(
                    self._task_id, f"validation_records:{self._run_id}:{candidate_id}",
                    "Search validation predictions are unavailable for this run and candidate",
                )
            raw_records = _read_and_validate_object(
                self._storage, self._task_id, ref, codec=self._codec
            )
        elif source != "evaluation":
            raise ValueError("source must be 'evaluation' or 'search'")
        elif isinstance(self._value, OptimizationResult):
            reports_map = _extract_reports_map(self._value.evaluation.reports)
            if not reports_map:
                raise ObjectNotFoundError(
                    self._task_id,
                    f"{self._run_id}:reports",
                    f"No evaluation reports available for run {self._run_id!r}",
                )
            if candidate_id is None:
                if len(reports_map) == 1:
                    resolved_cid = next(iter(reports_map))
                else:
                    raise ValueError(
                        "candidate_id is required when result contains multiple candidate reports"
                    )
            else:
                if candidate_id not in reports_map:
                    raise ObjectNotFoundError(
                        self._task_id,
                        f"{self._run_id}:{candidate_id}",
                        f"No evaluation report for candidate_id={candidate_id!r} in run {self._run_id!r}",
                    )
                resolved_cid = candidate_id
            report = reports_map[resolved_cid]
            raw_records = getattr(report, "records", None)
            if raw_records is None:
                raw_records = self._load_external_records(resolved_cid)
        elif self._mode == "evaluate":
            report_cid = getattr(self._value, "candidate_id", None)
            if candidate_id is not None and report_cid is not None and candidate_id != report_cid:
                raise ObjectNotFoundError(
                    self._task_id,
                    f"{self._run_id}:{candidate_id}",
                    f"EvaluationReport for run {self._run_id!r} belongs to candidate_id={report_cid!r}, "
                    f"not {candidate_id!r}",
                )
            resolved_cid = report_cid if report_cid is not None else candidate_id
            raw_records = getattr(self._value, "records", None)
            if raw_records is None:
                raw_records = self._load_external_records(resolved_cid)
        else:
            resolved_cid = candidate_id
            raw_records = self._load_external_records(resolved_cid)

        if raw_records is None:
            raise ObjectNotFoundError(
                self._task_id,
                f"{self._run_id}:{resolved_cid}",
                f"Prediction records are unavailable for run {self._run_id!r} "
                f"(candidate_id={resolved_cid!r})",
            )
        if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
            raise StorageCorruptionError("Prediction records must be a sequence")

        items, next_cursor, total = paginate_items(
            raw_records,
            task_id=self._task_id,
            revision=self._revision,
            scope="results.validation_records" if source == "search" else "results.records",
            params={"run_id": self._run_id, "candidate_id": resolved_cid},
            cursor=cursor,
            limit=limit,
        )
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def candidates_page(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[Any]:
        """Paginate search candidates for a ``search`` or ``run`` result."""
        search_res = self.search
        if search_res is None:
            raise ObjectNotFoundError(
                self._task_id,
                f"{self._run_id}:candidates",
                f"Result for run {self._run_id!r} does not contain search candidates",
            )
        items, next_cursor, total = paginate_items(
            search_res.candidates,
            task_id=self._task_id,
            revision=self._revision,
            scope="results.candidates",
            params={"run_id": self._run_id},
            cursor=cursor,
            limit=limit,
        )
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def iterations_page(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[Any]:
        """Paginate search iteration records for a ``search`` or ``run`` result."""
        search_res = self.search
        if search_res is None:
            raise ObjectNotFoundError(
                self._task_id,
                f"{self._run_id}:iterations",
                f"Result for run {self._run_id!r} does not contain search iterations",
            )
        items, next_cursor, total = paginate_items(
            search_res.iterations,
            task_id=self._task_id,
            revision=self._revision,
            scope="results.iterations",
            params={"run_id": self._run_id},
            cursor=cursor,
            limit=limit,
        )
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def reports_page(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[Any]:
        """Paginate evaluation reports attached to this result."""
        reports_seq = tuple(self.reports.values())
        items, next_cursor, total = paginate_items(
            reports_seq,
            task_id=self._task_id,
            revision=self._revision,
            scope="results.reports",
            params={"run_id": self._run_id},
            cursor=cursor,
            limit=limit,
        )
        return Page(items=items, next_cursor=next_cursor, total_count=total)


class TaskDatasets:
    """Lazy version-pinned access to registered dataset snapshots and dataset actions."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[DatasetSummary]:
        entries = tuple(self._view._root["datasets"].items())
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="datasets.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        summaries: list[DatasetSummary] = []
        for version, ref in page_entries:
            ds = self._load_dataset(version, ref)
            splits: list[str] = ["train", "validation"]
            test_count: int | None = None
            if ds.test is not None:
                splits.append("test")
                test_count = len(ds.test)
            summaries.append(
                DatasetSummary(
                    version=version,
                    train_count=len(ds.train),
                    validation_count=len(ds.validation),
                    test_count=test_count,
                    splits=tuple(splits),
                    group_by=tuple(ds.group_by),
                )
            )
        return Page(items=tuple(summaries), next_cursor=next_cursor, total_count=total)

    def get(self, version: str) -> Dataset:
        _require_nonblank("version", version)
        ref = self._view._root["datasets"].get(version)
        if ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"datasets:{version}",
                f"Dataset version {version!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._load_dataset(version, ref)

    def examples(
        self,
        version: str,
        split: str,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[dspy.Example]:
        """Paginate examples from a specific split of a registered dataset snapshot."""
        _require_nonblank("version", version)
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unsupported dataset split: {split!r}")
        ds = self.get(version)
        rows = getattr(ds, split)
        if rows is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"datasets:{version}:{split}",
                f"Dataset version {version!r} has no {split!r} split",
            )
        items, next_cursor, total = paginate_items(
            rows,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="datasets.examples",
            params={"version": version, "split": split},
            cursor=cursor,
            limit=limit,
        )
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def validate(
        self,
        *,
        dataset_version: str | None = None,
        require_test: bool = False,
    ) -> Any:
        """Validate a dataset snapshot without loading or calling any model."""
        return self._view._require_engine()._validate_task_dataset(
            self._view.task_id,
            dataset_version=dataset_version,
            require_test=require_test,
            revision=self._view.revision,
        )

    def apply_reviews(
        self,
        decisions: Sequence[Any],
        *,
        sample_set_ref: str | None = None,
        new_version: str | None = None,
        commit_id: str | None = None,
    ) -> Any:
        """Build a read-only ``DatasetMutationPlan`` to apply human review decisions."""
        return self._view._require_engine()._plan_apply_reviews(
            self._view,
            decisions=decisions,
            sample_set_ref=sample_set_ref,
            new_version=new_version,
            commit_id=commit_id,
        )

    def add_samples(
        self,
        examples: Sequence[dspy.Example],
        *,
        split: str = "train",
        new_version: str | None = None,
        label_versions: Mapping[str, str] | None = None,
        commit_id: str | None = None,
    ) -> Any:
        """Build a read-only ``DatasetMutationPlan`` to append development samples."""
        return self._view._require_engine()._plan_add_samples(
            self._view,
            examples=examples,
            split=split,
            new_version=new_version,
            label_versions=label_versions,
            commit_id=commit_id,
        )

    def _load_dataset(self, version: str, ref: str) -> Dataset:
        obj = self._view._read_reachable("datasets", version, ref)
        if not isinstance(obj, Dataset):
            raise StorageCorruptionError(
                f"Dataset entry {version!r} decoded to {type(obj).__name__}, expected Dataset"
            )
        if obj.version is not None and obj.version != version:
            raise StorageCorruptionError(
                f"Dataset entry {version!r} has mismatched internal version {obj.version!r}"
            )
        return obj


class TaskSpecs:
    """Lazy version-pinned access to persisted ``ClassificationSpec`` rule assets."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[Any]:
        specs_map = self._view._root.get("specs", {})
        entries = tuple(specs_map.items())
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="specs.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        items = tuple(self._load_spec(spec_id, ref) for spec_id, ref in page_entries)
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def get(self, spec_id: str) -> Any:
        _require_nonblank("spec_id", spec_id)
        ref = self._view._root.get("specs", {}).get(spec_id)
        if ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"specs:{spec_id}",
                f"ClassificationSpec {spec_id!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._load_spec(spec_id, ref)

    def _load_spec(self, spec_id: str, ref: str) -> Any:
        obj = self._view._read_reachable("specs", spec_id, ref)
        if isinstance(obj, dspy.Module):
            raise StorageCorruptionError("Stored ClassificationSpec cannot be a live dspy.Module")
        sid = getattr(obj, "spec_id", None)
        if sid is not None and sid != spec_id:
            raise StorageCorruptionError(
                f"ClassificationSpec {spec_id!r} has mismatched spec_id={sid!r}"
            )
        return obj


class TaskModels:
    """Lazy version-pinned access to ``ModelProfile`` snapshots referenced by this task."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[ModelProfile]:
        models_map = self._view._root.get("models", {})
        entries = tuple(models_map.items())
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="models.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        items = tuple(self._load_model(profile_id, ref) for profile_id, ref in page_entries)
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def get(self, profile_id: str) -> ModelProfile:
        _require_nonblank("profile_id", profile_id)
        ref = self._view._root.get("models", {}).get(profile_id)
        if ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"models:{profile_id}",
                f"ModelProfile {profile_id!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._load_model(profile_id, ref)

    def _load_model(self, profile_id: str, ref: str) -> ModelProfile:
        obj = self._view._read_reachable("models", profile_id, ref)
        if not isinstance(obj, ModelProfile):
            raise StorageCorruptionError(
                f"ModelProfile entry {profile_id!r} decoded to {type(obj).__name__}"
            )
        if obj.profile_id != profile_id:
            raise StorageCorruptionError(
                f"ModelProfile entry {profile_id!r} has mismatched profile_id={obj.profile_id!r}"
            )
        return obj


class TaskPrograms:
    """Lazy version-pinned access to executable ``Program`` bindings."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def create(
        self,
        spec_id: str,
        model_profile_id: str,
        *,
        program_id: str | None = None,
        expected_revision: int | None = None,
        commit_id: str | None = None,
    ) -> Program:
        """Bind a persisted ``ClassificationSpec`` and ``ModelProfile`` into a new ``Program``."""
        return self._view._require_engine()._create_program_binding(
            self._view,
            spec_id=spec_id,
            model_profile_id=model_profile_id,
            program_id=program_id,
            expected_revision=(
                self._view.revision if expected_revision is None else expected_revision
            ),
            commit_id=commit_id,
        )

    def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[Any]:
        entries = tuple(self._view._root["programs"].items())
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="programs.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        assets = tuple(
            self._load_program(program_id, ref) for program_id, ref in page_entries
        )
        return Page(items=assets, next_cursor=next_cursor, total_count=total)

    def get(self, program_id: str) -> Any:
        _require_nonblank("program_id", program_id)
        ref = self._view._root["programs"].get(program_id)
        if ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"programs:{program_id}",
                f"Program {program_id!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._load_program(program_id, ref)

    def _load_program(self, program_id: str, ref: str) -> Any:
        obj = self._view._read_reachable("programs", program_id, ref)
        if isinstance(obj, dspy.Module):
            raise StorageCorruptionError("Stored program asset cannot be a live dspy.Module")
        pid = getattr(obj, "program_id", None)
        if pid is not None and pid != program_id:
            raise StorageCorruptionError(
                f"Program asset {program_id!r} has mismatched program_id={pid!r}"
            )
        return obj


class TaskRuns:
    """Lazy version-pinned access to execution history (newest first)."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def list(
        self,
        *,
        mode: str | None = None,
        status: str | None = None,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[RunRecord]:
        if mode is not None:
            _require_nonblank("mode", mode)
        if status is not None:
            _require_nonblank("status", status)
        entries = tuple(reversed(self._view._root["runs"].items()))
        params = {"mode": mode, "status": status}
        if mode is None and status is None:
            page_entries, next_cursor, total = paginate_items(
                entries,
                task_id=self._view.task_id,
                revision=self._view.revision,
                scope="runs.list",
                params=params,
                cursor=cursor,
                limit=limit,
            )
            records = tuple(self._load_run(run_id, ref) for run_id, ref in page_entries)
            return Page(items=records, next_cursor=next_cursor, total_count=total)

        filtered: list[RunRecord] = []
        for run_id, ref in entries:
            rec = self._load_run(run_id, ref)
            if mode is not None and rec.mode != mode:
                continue
            if status is not None and rec.status != status:
                continue
            filtered.append(rec)
        items, next_cursor, total = paginate_items(
            filtered,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="runs.list",
            params=params,
            cursor=cursor,
            limit=limit,
        )
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def get(self, run_id: str) -> RunRecord:
        _require_nonblank("run_id", run_id)
        ref = self._view._root["runs"].get(run_id)
        if ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"runs:{run_id}",
                f"Run {run_id!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._load_run(run_id, ref)

    def _load_run(self, run_id: str, ref: str) -> RunRecord:
        obj = self._view._read_reachable("runs", run_id, ref)
        if not isinstance(obj, RunRecord):
            raise StorageCorruptionError(
                f"Run entry {run_id!r} decoded to {type(obj).__name__}, expected RunRecord"
            )
        if obj.run_id != run_id:
            raise StorageCorruptionError(
                f"Run entry {run_id!r} has mismatched run_id={obj.run_id!r}"
            )
        return obj


class TaskResults:
    """Lazy version-pinned access to committed successful run results."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[ResultView]:
        entries = tuple(reversed(self._view._root["results"].items()))
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="results.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        views = tuple(self._load_result(run_id, ref) for run_id, ref in page_entries)
        return Page(items=views, next_cursor=next_cursor, total_count=total)

    def get(self, run_id: str) -> ResultView:
        _require_nonblank("run_id", run_id)
        ref = self._view._root["results"].get(run_id)
        if ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"results:{run_id}",
                f"Committed result for run {run_id!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._load_result(run_id, ref)

    def get_comparison(self, ref: str) -> Any:
        """Read a cross-run comparison summary registered under ``comparisons`` (or ``results``)."""
        _require_nonblank("ref", ref)
        comparisons = self._view._root.get("comparisons")
        if comparisons is not None and ref in comparisons:
            return self._view._read_reachable("comparisons", ref, comparisons[ref])
        if ref in self._view._root["results"]:
            return self._view._read_reachable("results", ref, self._view._root["results"][ref])
        raise ObjectNotFoundError(
            self._view.task_id,
            f"comparisons:{ref}",
            f"Comparison {ref!r} not found in task {self._view.task_id!r} "
            f"at revision {self._view.revision}",
        )

    def _load_result(self, run_id: str, ref: str) -> ResultView:
        obj = self._view._read_reachable("results", run_id, ref)
        external_records = self._view._root.get("records", {})
        return ResultView(
            run_id=run_id,
            value=obj,
            task_id=self._view.task_id,
            revision=self._view.revision,
            storage=self._view._storage,
            codec=self._view._codec,
            external_records_refs=external_records,
            validation_refs=self._view._root.get("validation_records"),
        )


def _normalize_tag_filter(name: str, tags: Iterable[str]) -> tuple[str, ...]:
    if isinstance(tags, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of tag strings, not {type(tags).__name__}")
    unique: set[str] = set()
    for tag in tags:
        _require_nonblank(f"{name} element", tag)
        unique.add(tag)
    return tuple(sorted(unique))


class TaskSamples:
    """Lazy version-pinned access to published sample sets and tag-filtered queries."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> SampleSetPage:
        entries = tuple(reversed(self._view._root["samples"].items()))
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="samples.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        summaries = tuple(
            self._to_summary(sample_ref, self._load_sample_set(sample_ref, obj_ref))
            for sample_ref, obj_ref in page_entries
        )
        return Page(items=summaries, next_cursor=next_cursor, total_count=total)

    def get(self, ref: str) -> Any:
        """Read the full stored ``SampleSetResult`` reachable under ``ref``."""
        _require_nonblank("ref", ref)
        obj_ref = self._view._root["samples"].get(ref)
        if obj_ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"samples:{ref}",
                f"Sample set {ref!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._load_sample_set(ref, obj_ref)

    def query(
        self,
        *,
        ref: str,
        target: str,
        any_tags: Iterable[str] = (),
        all_tags: Iterable[str] = (),
        trust: str | None = None,
        cursor: str | None = None,
        limit: int = 100,
    ) -> SamplePage:
        """Filter and paginate sample memberships for ``target`` in sample set ``ref``.

        Tag semantics:
        - ``any_tags``: union (OR) — membership must contain at least one tag.
        - ``all_tags``: intersection (AND) — membership must contain all tags.
        - When both are non-empty, both constraints must be satisfied.
        - When both are empty, no tag filter is applied.

        Deduplicates by ``sample_id`` within ``target`` (rejecting conflicting
        duplicates as corruption), sorts stably by ``sample_id``, and binds the
        pagination cursor to task, revision, sample set ref, target, and filters.
        """
        _require_nonblank("ref", ref)
        _require_nonblank("target", target)
        if trust is not None:
            _require_nonblank("trust", trust)
        any_tuple = _normalize_tag_filter("any_tags", any_tags)
        all_tuple = _normalize_tag_filter("all_tags", all_tags)
        any_set = frozenset(any_tuple)
        all_set = frozenset(all_tuple)

        obj_ref = self._view._root["samples"].get(ref)
        if obj_ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"samples:{ref}",
                f"Sample set {ref!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        sample_set = self._load_sample_set(ref, obj_ref)
        members = getattr(sample_set, "members", None)
        if members is None:
            raise StorageCorruptionError(
                f"Sample set {ref!r} is missing members and cannot be queried"
            )

        deduped: dict[str, Any] = {}
        for member in members:
            m_target = getattr(member, "target", None)
            m_sid = getattr(member, "sample_id", None)
            m_tags = getattr(member, "tags", None)
            m_trust = getattr(member, "trust", None)
            if type(m_target) is not str or type(m_sid) is not str or m_tags is None:
                raise StorageCorruptionError(
                    f"Malformed SampleMembership entry in sample set {ref!r}"
                )
            if m_target != target:
                continue
            existing = deduped.get(m_sid)
            if existing is not None:
                if existing != member:
                    raise StorageCorruptionError(
                        f"Conflicting duplicate membership for ({m_sid!r}, {target!r}) in {ref!r}"
                    )
                continue
            member_tags = frozenset(m_tags)
            if any_set and not member_tags.intersection(any_set):
                continue
            if all_set and not member_tags.issuperset(all_set):
                continue
            if trust is not None and m_trust != trust:
                continue
            deduped[m_sid] = member

        ordered = tuple(deduped[sid] for sid in sorted(deduped))
        params = {
            "ref": ref,
            "target": target,
            "any_tags": list(any_tuple),
            "all_tags": list(all_tuple),
            "trust": trust,
        }
        items, next_cursor, total = paginate_items(
            ordered,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="samples.query",
            params=params,
            cursor=cursor,
            limit=limit,
        )
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def _load_sample_set(self, sample_ref: str, obj_ref: str) -> Any:
        obj = self._view._read_reachable("samples", sample_ref, obj_ref)
        stored_ref = getattr(obj, "ref", None)
        if stored_ref is not None and stored_ref != sample_ref:
            raise StorageCorruptionError(
                f"Sample set entry {sample_ref!r} has mismatched ref={stored_ref!r}"
            )
        return obj

    def _to_summary(self, sample_ref: str, obj: Any) -> SampleSetSummary:
        try:
            return SampleSetSummary(
                ref=sample_ref,
                snapshot_ref=obj.snapshot_ref,
                split=obj.split,
                policy_version=obj.policy_version,
                source_refs=tuple(obj.source_refs),
                counts=dict(obj.counts),
                unique_samples=obj.unique_samples,
                coverage=dict(obj.coverage),
                unavailable_checks=tuple(obj.unavailable_checks),
            )
        except AttributeError as exc:
            raise StorageCorruptionError(
                f"Sample set {sample_ref!r} is missing required summary attributes: {exc}"
            ) from exc


class TaskDiagnostics:
    """Lazy version-pinned access to diagnostic reports."""

    def __init__(self, view: Task) -> None:
        self._view = view

    def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[Any]:
        entries = tuple(reversed(self._view._root["diagnostics"].items()))
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=self._view.task_id,
            revision=self._view.revision,
            scope="diagnostics.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        reports = tuple(
            self._view._read_reachable("diagnostics", diag_ref, obj_ref)
            for diag_ref, obj_ref in page_entries
        )
        return Page(items=reports, next_cursor=next_cursor, total_count=total)

    def get(self, ref: str) -> Any:
        _require_nonblank("ref", ref)
        obj_ref = self._view._root["diagnostics"].get(ref)
        if obj_ref is None:
            raise ObjectNotFoundError(
                self._view.task_id,
                f"diagnostics:{ref}",
                f"Diagnostic report {ref!r} not found in task {self._view.task_id!r} "
                f"at revision {self._view.revision}",
            )
        return self._view._read_reachable("diagnostics", ref, obj_ref)


class Task:
    """Immutable, lazy, revision-pinned handle for a committed task.

    Opening a ``Task`` reads only the single root catalog for the pinned
    ``revision`` (zero object reads). Sub-views (:attr:`datasets`,
    :attr:`specs`, :attr:`models`, :attr:`programs`, :attr:`runs`,
    :attr:`results`, :attr:`samples`, :attr:`diagnostics`) and
    :attr:`definition` read objects strictly on demand, re-checking reachability
    against the pinned catalog and invoking ``storage.read_object`` on every
    read so adapter authorization stays current.

    Execution methods (:meth:`evaluate`, :meth:`optimize`, :meth:`replay`,
    :meth:`compare`, :meth:`diagnose`) return read-only ``Plan`` objects whose
    synchronous ``.execute(control=...)`` validates CAS ``expected_revision``.
    """

    def __init__(
        self,
        *,
        storage: TaskStorage,
        task_id: str,
        revision: int,
        root: Mapping[str, Any],
        codec: Codec | None = None,
        engine: Any | None = None,
    ) -> None:
        self._storage = storage
        self._task_id = task_id
        self._revision = revision
        self._root = freeze_root(root)
        self._codec = codec or Codec()
        self._engine = engine
        self._datasets = TaskDatasets(self)
        self._specs = TaskSpecs(self)
        self._models = TaskModels(self)
        self._programs = TaskPrograms(self)
        self._runs = TaskRuns(self)
        self._results = TaskResults(self)
        self._samples = TaskSamples(self)
        self._diagnostics = TaskDiagnostics(self)

    @classmethod
    def load(
        cls,
        storage: TaskStorage,
        task_id: str,
        *,
        revision: int | None = None,
        extra_types: Iterable[type] = (),
        engine: Any | None = None,
    ) -> Task:
        """Load a committed task at ``revision`` (or latest committed revision if ``None``)."""
        _require_nonblank("task_id", task_id)
        if revision is not None and (type(revision) is not int or revision < 1):
            raise ValueError("revision must be a positive integer or None")
        row = storage.read_root(task_id, revision=revision)
        if row is None:
            raise TaskNotFoundError(task_id, revision=revision)
        actual_rev, raw_root = row
        if type(actual_rev) is not int or actual_rev < 1:
            raise StorageCorruptionError(f"Storage returned invalid root revision {actual_rev!r}")
        if revision is not None and actual_rev != revision:
            raise StorageCorruptionError(
                f"Storage returned revision {actual_rev} when revision {revision} was requested"
            )
        parsed = decode_root_envelope(task_id, raw_root)
        return cls(
            storage=storage,
            task_id=task_id,
            revision=actual_rev,
            root=parsed,
            codec=Codec(extra_types=extra_types),
            engine=engine,
        )

    def _require_engine(self) -> Any:
        if self._engine is None:
            raise ValueError(
                "Task handle is read-only (no SprintEngine attached); open via engine.tasks.get()"
            )
        # The same task_id and revision can exist in independent storage namespaces.
        # Bind the entire operation, including catalog reads, to this handle's storage.
        bind = getattr(self._engine, "_for_storage", None)
        if bind is not None:
            return bind(self._storage)
        if self._engine.storage is not self._storage:
            raise ValueError("Task storage no longer matches the attached engine")
        return self._engine

    def _bind_engine(self, engine: Any) -> Task:
        return Task(
            storage=self._storage,
            task_id=self._task_id,
            revision=self._revision,
            root=self._root,
            codec=self._codec,
            # Never retain an operation's temporary gateway or runtime bindings.
            engine=getattr(engine, "_storage_owner", engine),
        )

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def active_run_id(self) -> str | None:
        return self._root["active"]

    @property
    def definition(self) -> Any:
        ref = self._root["definition"]
        if ref is None:
            return None
        return _read_and_validate_object(
            self._storage, self._task_id, ref, codec=self._codec
        )

    @property
    def datasets(self) -> TaskDatasets:
        return self._datasets

    @property
    def specs(self) -> TaskSpecs:
        return self._specs

    @property
    def models(self) -> TaskModels:
        return self._models

    @property
    def programs(self) -> TaskPrograms:
        return self._programs

    @property
    def runs(self) -> TaskRuns:
        return self._runs

    @property
    def results(self) -> TaskResults:
        return self._results

    @property
    def samples(self) -> TaskSamples:
        return self._samples

    @property
    def diagnostics(self) -> TaskDiagnostics:
        return self._diagnostics

    def refresh(self) -> Task:
        """Reload the latest committed revision of this task while preserving engine binding."""
        return Task.load(self._storage, self._task_id, engine=self._engine)

    def resolve_commit(self, commit_id: str) -> int | None:
        """Query storage for an unconfirmed ``commit_id`` on this task."""
        return resolve_commit(self._storage, self._task_id, commit_id)

    def mark_interrupted(
        self,
        run_id: str,
        *,
        expected_revision: int | None = None,
        authorized_by: str | None = None,
        lease_revoked: bool = False,
        reason: str | None = None,
        commit_id: str | None = None,
    ) -> Task:
        """Mark a lost active run as INTERRUPTED and release the task lock."""
        target_rev = self._revision if expected_revision is None else expected_revision
        return self._require_engine().mark_interrupted(
            self._task_id,
            run_id,
            expected_revision=target_rev,
            authorized_by=authorized_by,
            lease_revoked=lease_revoked,
            reason=reason,
            commit_id=commit_id,
        )

    def evaluate(
        self,
        program_id: str,
        *,
        split: str,
        dataset_version: str | None = None,
        family_id: str | None = None,
    ) -> Any:
        """Build a read-only ``EvaluationPlan`` pinned to this task's revision."""
        return self._require_engine()._plan_evaluate(
            self,
            program_id=program_id,
            split=split,
            dataset_version=dataset_version,
            family_id=family_id,
        )

    def optimize(
        self,
        program_id: str | None = None,
        *,
        mode: str = "search",
        optimizer: GEPAConfig | None = None,
        reflection_profile: str | ModelProfile | None = None,
        baseline_evaluation: str | None = "auto",
        sample_plan: Any = None,
        stop_condition: Any = None,
    ) -> Any:
        """Build a read-only ``OptimizationPlan`` pinned to this task's revision."""
        return self._require_engine()._plan_optimize(
            self,
            program_id=program_id,
            mode=mode,
            optimizer=optimizer,
            reflection_profile=reflection_profile,
            baseline_evaluation=baseline_evaluation,
            sample_plan=sample_plan,
            stop_condition=stop_condition,
        )

    def replay(
        self,
        predictions: Iterable[Any],
        *,
        split: str,
        dataset_version: str | None = None,
        candidate_ref: tuple[str, str] | None = None,
        family_id: str | None = None,
        model_profile: str | ModelProfile | None = None,
    ) -> Any:
        """Build a read-only ``ReplayPlan`` pinned to this task's revision."""
        return self._require_engine()._plan_replay(
            self,
            predictions=predictions,
            split=split,
            dataset_version=dataset_version,
            candidate_ref=candidate_ref,
            family_id=family_id,
            model_profile=model_profile,
        )

    def compare(
        self,
        report_refs: Sequence[str | tuple[str, str]],
        *,
        baseline_ref: str | tuple[str, str] | None = None,
        comparison_ref: str | None = None,
        commit_id: str | None = None,
    ) -> Any:
        """Build a read-only ``ComparisonPlan`` pinned to this task's revision."""
        return self._require_engine()._plan_compare(
            self,
            report_refs=report_refs,
            baseline_ref=baseline_ref,
            comparison_ref=comparison_ref,
            commit_id=commit_id,
        )

    def diagnose(
        self,
        plan: Any,
        *,
        dataset_version: str | None = None,
        ref: str | None = None,
        commit_id: str | None = None,
    ) -> Any:
        """Build a read-only ``DiagnosticPlan`` pinned to this task's revision."""
        return self._require_engine()._plan_diagnose(
            self,
            plan=plan,
            dataset_version=dataset_version,
            ref=ref,
            commit_id=commit_id,
        )

    def _read_reachable(self, section: str, entry_key: str, ref: str) -> Any:
        section_map = self._root.get(section)
        if section_map is None or section_map.get(entry_key) != ref:
            raise AccessDeniedError(
                f"Reference {ref!r} is not reachable under {section!r}[{entry_key!r}] "
                f"in task {self._task_id!r} revision {self._revision}"
            )
        return _read_and_validate_object(
            self._storage, self._task_id, ref, codec=self._codec
        )

    def __repr__(self) -> str:
        return f"Task(task_id={self._task_id!r}, revision={self._revision})"


def load_task(
    storage: TaskStorage,
    task_id: str,
    *,
    revision: int | None = None,
    extra_types: Iterable[type] = (),
) -> Task:
    """Open a lazy revision-pinned :class:`Task` handle without requiring gateway credentials."""
    return Task.load(storage, task_id, revision=revision, extra_types=extra_types)
