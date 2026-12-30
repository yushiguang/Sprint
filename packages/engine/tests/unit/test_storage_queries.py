"""Unit tests for lazy TaskView queries, pagination, result detail pages, and sample filtering."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dspy
import pytest

from sprint.engine import ModelProfile, SprintEngine
from sprint.engine._contracts import ClassificationTarget, Dataset
from sprint.engine._persistence import Repository
from sprint.engine.results import (
    EvaluationResult,
    OptimizationResult,
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
    SearchCandidate,
    SearchIterationRecord,
    SearchResult,
)
from sprint.engine.storage import (
    AccessDeniedError,
    CursorError,
    MemoryTaskStorage,
    ObjectNotFoundError,
    StorageCorruptionError,
    TaskStorage,
)
from sprint.engine.tasks import RunRecord, load_task


def _load_sqlite_storage_cls() -> type:
    example_path = Path(__file__).resolve().parents[2] / "examples" / "sqlite_storage.py"
    spec = importlib.util.spec_from_file_location("sqlite_storage_example", example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SQLiteStorage


SQLiteStorage = _load_sqlite_storage_cls()


# Lightweight test dataclasses standing in for concurrently-owned modules
# (assets.py, sample_sets.py, diagnostics.py, _evaluation.py), explicitly
# passed via extra_types to exercise exact domain shapes without colliding.
@dataclass(frozen=True)
class _ProgramAsset:
    program_id: str
    schema_version: int
    search_run_id: str
    candidate_id: str
    instructions: str


@dataclass(frozen=True)
class _TagEvidence:
    tag: str
    reason_code: str
    source_ref: str


@dataclass(frozen=True)
class _SampleMembership:
    sample_id: str
    target: str
    trust: str
    tags: frozenset[str]
    reasons: tuple[_TagEvidence, ...]
    group_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SampleSetResult:
    snapshot_ref: str
    split: str
    policy_version: str
    source_refs: tuple[str, ...]
    counts: Mapping[tuple[str, str], int]
    unique_samples: int
    coverage: Mapping[tuple[str, str], tuple[int, int]]
    unavailable_checks: tuple[str, ...]
    members: tuple[_SampleMembership, ...] | None
    ref: str | None = None


@dataclass(frozen=True)
class _DiagnosticReport:
    ref: str
    policy_version: str
    review_items: tuple[dict[str, Any], ...]
    collection_requests: tuple[dict[str, Any], ...]
    unavailable_checks: tuple[str, ...]


@dataclass(frozen=True)
class _EvaluationReport:
    run_id: str
    search_run_id: str | None
    candidate_id: str
    split: str
    total_count: int
    valid_count: int
    invalid_count: int
    mean_score: float
    exact_match_accuracy: float
    records: tuple[PredictionRecord, ...] | None


@dataclass(frozen=True)
class _EvaluationComparison:
    baseline: tuple[str, str]
    candidate: tuple[str, str]
    both_correct: int
    fixed: int
    regressed: int
    both_wrong: int
    metric_deltas: Mapping[tuple[str, ...], float | None]


EXTRA_TYPES = (
    _ProgramAsset,
    _TagEvidence,
    _SampleMembership,
    _SampleSetResult,
    _DiagnosticReport,
    _EvaluationReport,
    _EvaluationComparison,
)


class _MeteredAuthStorage:
    """Proxy counting read_root/read_object calls and enforcing revocable read access."""

    def __init__(self, inner: TaskStorage) -> None:
        self.inner = inner
        self.root_reads = 0
        self.object_reads = 0
        self.allowed = True

    def reset_counts(self) -> None:
        self.root_reads = 0
        self.object_reads = 0

    def read_root(self, task_id: str, *, revision: int | None = None) -> tuple[int, bytes] | None:
        if not self.allowed:
            raise AccessDeniedError("read_root access revoked")
        self.root_reads += 1
        return self.inner.read_root(task_id, revision=revision)

    def put_object(self, task_id: str, key: str, data: bytes) -> None:
        self.inner.put_object(task_id, key, data)

    def read_object(self, task_id: str, key: str) -> bytes:
        if not self.allowed:
            raise AccessDeniedError("read_object access revoked")
        self.object_reads += 1
        return self.inner.read_object(task_id, key)

    def commit_root(
        self, task_id: str, *, expected_revision: int, commit_id: str, data: bytes
    ) -> int:
        return self.inner.commit_root(
            task_id, expected_revision=expected_revision, commit_id=commit_id, data=data
        )

    def find_commit(self, task_id: str, commit_id: str) -> int | None:
        return self.inner.find_commit(task_id, commit_id)

    def list_tasks(
        self, *, cursor: str | None = None, limit: int = 100
    ) -> tuple[tuple[str, ...], str | None]:
        if not self.allowed:
            raise AccessDeniedError("list_tasks access revoked")
        return self.inner.list_tasks(cursor=cursor, limit=limit)  # type: ignore[attr-defined]


@pytest.fixture(params=["memory", "sqlite"])
def storage(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "memory":
        yield _MeteredAuthStorage(MemoryTaskStorage())
    else:
        with SQLiteStorage(tmp_path / "queries.db") as sqlite_adapter:
            yield _MeteredAuthStorage(sqlite_adapter)


def _make_pred_record(cid: str, sid: str, gold: str, pred: str | None) -> PredictionRecord:
    valid = pred in ("A", "B", "C")
    score = 1.0 if pred == gold else 0.0
    return PredictionRecord(
        candidate_id=cid,
        sample_id=sid,
        entity_ids={"book_id": f"b-{sid}"},
        gold={"completeness": gold},
        predicted={"completeness": pred},
        status=PredictionStatus.VALID if valid else PredictionStatus.INVALID_LABEL,
        score=score,
        target_scores={"completeness": score},
    )


def _seed_rich_task(storage: _MeteredAuthStorage, task_id: str = "book-reviews") -> int:
    repo = Repository(storage, task_id, extra_types=EXTRA_TYPES)
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    repo.root["definition"] = repo.put({"targets": (target,), "seed": 42})

    # Two dataset versions
    ds_v1 = Dataset(
        train=[
            dspy.Example(sample_id=f"tr-{i}", review=f"review {i}", label="A").with_inputs("review")
            for i in range(5)
        ],
        validation=[
            dspy.Example(sample_id=f"va-{i}", review=f"val {i}", label="B").with_inputs("review")
            for i in range(3)
        ],
        test=[
            dspy.Example(sample_id=f"te-{i}", review=f"test {i}", label="C").with_inputs("review")
            for i in range(4)
        ],
        version="v1",
        group_by=("book_id",),
    )
    ds_v2 = Dataset(
        train=ds_v1.train[:2],
        validation=ds_v1.validation[:1],
        test=None,
        version="v2",
    )
    repo.root["datasets"]["v1"] = repo.put(ds_v1)
    repo.root["datasets"]["v2"] = repo.put(ds_v2)

    # Three program assets
    for idx in range(3):
        pid = f"prog-{idx}"
        asset = _ProgramAsset(
            program_id=pid,
            schema_version=1,
            search_run_id="run-opt",
            candidate_id=str(idx),
            instructions=f"instruction v{idx}",
        )
        repo.root["programs"][pid] = repo.put(asset)

    # Sample set with multi-tag memberships across two targets
    ev_sus = _TagEvidence("SUSPECTED_LABEL", "CONSISTENT_DISAGREEMENT", "run-eval")
    ev_low = _TagEvidence("LOW_MARGIN", "MARGIN_BELOW_THRESHOLD", "run-eval")
    ev_bnd = _TagEvidence("BOUNDARY", "MARGIN_BELOW_THRESHOLD", "run-eval")
    members = (
        _SampleMembership("s3", "completeness", "TRUSTED", frozenset({"LOW_MARGIN", "BOUNDARY"}), (ev_low, ev_bnd)),
        _SampleMembership("s1", "completeness", "PENDING", frozenset({"SUSPECTED_LABEL", "LOW_MARGIN", "BOUNDARY"}), (ev_sus, ev_low, ev_bnd)),
        # Identical duplicate (s1, completeness) should deduplicate cleanly
        _SampleMembership("s1", "completeness", "PENDING", frozenset({"SUSPECTED_LABEL", "LOW_MARGIN", "BOUNDARY"}), (ev_sus, ev_low, ev_bnd)),
        _SampleMembership("s2", "completeness", "SUSPECT", frozenset({"SUSPECTED_LABEL"}), (ev_sus,)),
        _SampleMembership("s4", "completeness", "TRUSTED", frozenset({"HARD"}), (_TagEvidence("HARD", "PERSISTENT_ERROR", "run-eval"),)),
        _SampleMembership("s1", "sentiment", "TRUSTED", frozenset({"SUSPECTED_LABEL"}), (ev_sus,)),
    )
    full_sample_set = _SampleSetResult(
        snapshot_ref="v1",
        split="train",
        policy_version="diag-v1",
        source_refs=("run-eval",),
        counts={("completeness", "SUSPECTED_LABEL"): 2, ("completeness", "LOW_MARGIN"): 2},
        unique_samples=4,
        coverage={("completeness", "margin"): (5, 0)},
        unavailable_checks=(),
        members=members,
        ref="ss-1",
    )
    summary_sample_set = _SampleSetResult(
        snapshot_ref="v1",
        split="train",
        policy_version="diag-v1",
        source_refs=("run-eval",),
        counts=full_sample_set.counts,
        unique_samples=4,
        coverage=full_sample_set.coverage,
        unavailable_checks=(),
        members=None,
        ref="ss-1",
    )
    repo.root["samples"]["ss-1"] = repo.put(full_sample_set)

    # Diagnostic report (including zero-member coverage gap)
    diag = _DiagnosticReport(
        ref="diag-1",
        policy_version="diag-v1",
        review_items=({"sample_id": "s1", "target": "completeness"},),
        collection_requests=({"kind": "min_support", "label": "C", "missing": 10},),
        unavailable_checks=("contrast_library",),
    )
    repo.root["diagnostics"]["diag-1"] = repo.put(diag)

    # Build SearchResult, OptimizationResult, and standalone EvaluationReport
    cands = tuple(
        SearchCandidate(
            candidate_id=str(i),
            program=None,
            parent_ids=() if i == 0 else ("0",),
            validation_score=0.5 + 0.1 * i,
            objective_scores={"acc": 0.5 + 0.1 * i},
            validation_sample_scores={"va-0": 1.0},
            discovery_metric_calls=i + 1,
            program_id=f"prog-{i}",
        )
        for i in range(3)
    )
    iters = tuple(
        SearchIterationRecord(
            iteration=i,
            branch="mutate",
            parent_ids=("0",),
            minibatches=(("tr-0", "tr-1"),),
            outcome="accepted",
            candidate_id=str(i),
        )
        for i in range(1, 4)
    )
    stats = RuntimeStatistics(task_requests=10, reflection_requests=2)

    search_only = SearchResult(
        run_id="run-search",
        candidates=cands,
        baseline_id="0",
        optimizer_best_id="2",
        seed=42,
        iterations=iters,
        statistics={"evals": 12},
        runtime_statistics=stats,
        sample_sets=summary_sample_set,
    )
    recs_0 = tuple(_make_pred_record("0", f"te-{i}", "A", "A" if i % 2 == 0 else "B") for i in range(5))
    recs_1 = tuple(_make_pred_record("1", f"te-{i}", "A", "A") for i in range(5))
    rep_0 = _EvaluationReport("run-opt", "run-opt", "0", "test", 5, 5, 0, 0.6, 0.6, recs_0)
    rep_1 = _EvaluationReport("run-opt", "run-opt", "1", "test", 5, 5, 0, 1.0, 1.0, recs_1)
    comp_01 = _EvaluationComparison(
        baseline=("run-opt", "0"),
        candidate=("run-opt", "1"),
        both_correct=3,
        fixed=2,
        regressed=0,
        both_wrong=0,
        metric_deltas={("targets", "completeness", "A", "recall"): 0.4},
    )
    opt_result = OptimizationResult(
        search=SearchResult(
            run_id="run-opt",
            candidates=cands[:2],
            baseline_id="0",
            optimizer_best_id="1",
            seed=42,
            iterations=iters[:2],
            statistics={"evals": 8},
            runtime_statistics=stats,
            sample_sets=summary_sample_set,
        ),
        evaluation=EvaluationResult(
            reports={"0": rep_0, "1": rep_1},
            comparisons={"1": comp_01},
        ),
        runtime_statistics=stats,
    )
    eval_report_external = _EvaluationReport(
        run_id="run-eval-ext",
        search_run_id=None,
        candidate_id="0",
        split="test",
        total_count=3,
        valid_count=3,
        invalid_count=0,
        mean_score=1.0,
        exact_match_accuracy=1.0,
        records=None,  # Stored externally in root["records"]
    )
    eval_report_no_records = _EvaluationReport(
        run_id="run-eval-norec",
        search_run_id=None,
        candidate_id="0",
        split="test",
        total_count=2,
        valid_count=2,
        invalid_count=0,
        mean_score=1.0,
        exact_match_accuracy=1.0,
        records=None,
    )

    # Register runs in chronological order (runs.list() must return newest first!)
    runs = [
        RunRecord("run-search", "search", "SUCCEEDED", "v1", "prog-0", has_sample_sets=True),
        RunRecord("run-failed", "run", "FAILED", "v1", "prog-0", partial={"search": search_only}, error={"code": "MODEL"}),
        RunRecord("run-opt", "run", "SUCCEEDED", "v1", "prog-0", has_sample_sets=True),
        RunRecord("run-eval-ext", "evaluate", "SUCCEEDED", "v1", "prog-1"),
        RunRecord("run-eval-norec", "evaluate", "SUCCEEDED", "v1", "prog-1"),
    ]
    for rec in runs:
        repo.root["runs"][rec.run_id] = repo.put(rec)

    repo.root["results"]["run-search"] = repo.put(search_only)
    repo.root["results"]["run-opt"] = repo.put(opt_result)
    repo.root["results"]["run-eval-ext"] = repo.put(eval_report_external)
    repo.root["results"]["run-eval-norec"] = repo.put(eval_report_no_records)
    repo.root["records"] = {"run-eval-ext:0": repo.put(recs_0[:3])}
    repo.root["comparisons"] = {"cmp-cross-run": repo.put(comp_01)}

    return repo.commit(0, commit_id="seed-rich")


def test_lazy_loading_and_per_read_authorization(storage: _MeteredAuthStorage) -> None:
    _seed_rich_task(storage)
    storage.reset_counts()

    # Opening TaskView reads ONLY the root catalog: 0 object reads!
    task = load_task(storage, "book-reviews", extra_types=EXTRA_TYPES)
    assert storage.root_reads == 1
    assert storage.object_reads == 0
    assert task.task_id == "book-reviews"
    assert task.revision == 1
    assert task.active_run_id is None
    # Accessing sub-view properties does 0 object reads!
    _ = (task.datasets, task.programs, task.runs, task.results, task.samples, task.diagnostics)
    assert storage.object_reads == 0

    # Reading one result reads exactly 1 object!
    res = task.results.get("run-search")
    assert storage.object_reads == 1
    assert res.sample_sets.ref == "ss-1"

    # Paginated runs.list(limit=2) reads ONLY 2 RunRecord objects (out of 5 total)!
    storage.reset_counts()
    page1 = task.runs.list(limit=2)
    assert storage.object_reads == 2
    assert [r.run_id for r in page1.items] == ["run-eval-norec", "run-eval-ext"]
    assert page1.total_count == 5
    assert page1.has_more

    # Revoking storage authorization immediately blocks reads on the already-open TaskView!
    storage.allowed = False
    with pytest.raises(AccessDeniedError):
        task.runs.get("run-opt")
    with pytest.raises(AccessDeniedError):
        _ = task.definition


def test_datasets_programs_runs_diagnostics_pagination(storage: _MeteredAuthStorage) -> None:
    _seed_rich_task(storage)
    task = load_task(storage, "book-reviews", extra_types=EXTRA_TYPES)

    # Datasets list + get + split examples pagination
    ds_page1 = task.datasets.list(limit=1)
    assert len(ds_page1.items) == 1
    assert ds_page1.items[0].version == "v1"
    assert ds_page1.items[0].train_count == 5
    assert ds_page1.items[0].test_count == 4
    assert ds_page1.items[0].splits == ("train", "validation", "test")
    assert ds_page1.items[0].group_by == ("book_id",)
    ds_page2 = task.datasets.list(cursor=ds_page1.next_cursor, limit=1)
    assert ds_page2.items[0].version == "v2"
    assert ds_page2.items[0].test_count is None
    assert ds_page2.next_cursor is None

    ex_p1 = task.datasets.examples("v1", "train", limit=2)
    ex_p2 = task.datasets.examples("v1", "train", cursor=ex_p1.next_cursor, limit=2)
    ex_p3 = task.datasets.examples("v1", "train", cursor=ex_p2.next_cursor, limit=2)
    all_ids = [e.sample_id for p in (ex_p1, ex_p2, ex_p3) for e in p.items]
    assert all_ids == ["tr-0", "tr-1", "tr-2", "tr-3", "tr-4"]
    assert ex_p3.next_cursor is None
    with pytest.raises(ObjectNotFoundError):
        task.datasets.examples("v2", "test")

    # Programs list + get
    prog_page = task.programs.list(limit=2)
    assert [p.program_id for p in prog_page.items] == ["prog-0", "prog-1"]
    assert task.programs.get("prog-2").instructions == "instruction v2"
    with pytest.raises(ObjectNotFoundError):
        task.programs.get("missing-prog")

    # Runs filtering + failed partial access vs results.get isolation
    eval_runs = task.runs.list(mode="evaluate", status="SUCCEEDED")
    assert [r.run_id for r in eval_runs.items] == ["run-eval-norec", "run-eval-ext"]
    failed = task.runs.get("run-failed")
    assert failed.status == "FAILED"
    assert failed.partial["search"].run_id == "run-search"
    # Failed runs must NEVER masquerade as succeeded results!
    with pytest.raises(ObjectNotFoundError):
        task.results.get("run-failed")

    # Diagnostics
    diag = task.diagnostics.get("diag-1")
    assert diag.collection_requests[0]["missing"] == 10
    assert task.diagnostics.list().items == (diag,)


def test_result_detail_pages_for_search_opt_and_evaluation(storage: _MeteredAuthStorage) -> None:
    _seed_rich_task(storage)
    task = load_task(storage, "book-reviews", extra_types=EXTRA_TYPES)

    # SearchResult detail pages: candidates + iterations
    search_view = task.results.get("run-search")
    assert search_view.mode == "search"
    assert search_view.search is search_view.value
    c_p1 = search_view.candidates_page(limit=2)
    c_p2 = search_view.candidates_page(cursor=c_p1.next_cursor, limit=2)
    assert [c.candidate_id for c in c_p1.items + c_p2.items] == ["0", "1", "2"]
    assert c_p2.next_cursor is None

    i_p1 = search_view.iterations_page(limit=2)
    i_p2 = search_view.iterations_page(cursor=i_p1.next_cursor, limit=2)
    assert [it.iteration for it in i_p1.items + i_p2.items] == [1, 2, 3]
    with pytest.raises(ObjectNotFoundError):
        search_view.records(candidate_id="0")

    # OptimizationResult detail pages: records per candidate + reports_page
    opt_view = task.results.get("run-opt")
    assert opt_view.mode == "run"
    assert opt_view.sample_sets.ref == "ss-1"
    with pytest.raises(ValueError, match="candidate_id is required"):
        opt_view.records()
    r_p1 = opt_view.records(candidate_id="0", limit=2)
    r_p2 = opt_view.records(candidate_id="0", cursor=r_p1.next_cursor, limit=2)
    r_p3 = opt_view.records(candidate_id="0", cursor=r_p2.next_cursor, limit=2)
    assert [r.sample_id for r in r_p1.items + r_p2.items + r_p3.items] == [
        "te-0", "te-1", "te-2", "te-3", "te-4"
    ]
    assert r_p3.next_cursor is None

    rep_page = opt_view.reports_page(limit=1)
    assert len(rep_page.items) == 1 and rep_page.has_more

    # External prediction records for EvaluationReport
    ext_view = task.results.get("run-eval-ext")
    assert ext_view.mode == "evaluate"
    ext_recs = ext_view.records(limit=2)
    assert [r.sample_id for r in ext_recs.items] == ["te-0", "te-1"]
    ext_recs2 = ext_view.records(cursor=ext_recs.next_cursor, limit=2)
    assert [r.sample_id for r in ext_recs2.items] == ["te-2"]

    # Missing prediction records must raise ObjectNotFoundError, never empty page!
    norec_view = task.results.get("run-eval-norec")
    with pytest.raises(ObjectNotFoundError):
        norec_view.records()

    # Cross-run comparison lookup
    cmp_val = task.results.get_comparison("cmp-cross-run")
    assert cmp_val.fixed == 2
    assert cmp_val.metric_deltas[("targets", "completeness", "A", "recall")] == 0.4


def test_sample_set_list_and_query_filtering(storage: _MeteredAuthStorage) -> None:
    _seed_rich_task(storage)
    task = load_task(storage, "book-reviews", extra_types=EXTRA_TYPES)

    # list() returns summaries without members
    ss_list = task.samples.list()
    assert len(ss_list.items) == 1
    assert ss_list.items[0].ref == "ss-1"
    assert ss_list.items[0].unique_samples == 4
    assert ss_list.items[0].counts[("completeness", "SUSPECTED_LABEL")] == 2
    assert not hasattr(ss_list.items[0], "members")

    # Empty tag filters: all deduplicated members for target, stably sorted by sample_id
    all_comp = task.samples.query(ref="ss-1", target="completeness")
    assert [m.sample_id for m in all_comp.items] == ["s1", "s2", "s3", "s4"]

    # any_tags (OR)
    any_page = task.samples.query(
        ref="ss-1", target="completeness", any_tags=("SUSPECTED_LABEL", "HARD")
    )
    assert [m.sample_id for m in any_page.items] == ["s1", "s2", "s4"]

    # all_tags (AND)
    all_page = task.samples.query(
        ref="ss-1", target="completeness", all_tags=("SUSPECTED_LABEL", "LOW_MARGIN")
    )
    assert [m.sample_id for m in all_page.items] == ["s1"]

    # Combined any_tags + all_tags (both constraints must hold)
    combined = task.samples.query(
        ref="ss-1",
        target="completeness",
        any_tags=("SUSPECTED_LABEL", "HARD"),
        all_tags=("BOUNDARY",),
    )
    assert [m.sample_id for m in combined.items] == ["s1"]

    # Trust filter + pagination
    p1 = task.samples.query(
        ref="ss-1", target="completeness", any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"), limit=2
    )
    p2 = task.samples.query(
        ref="ss-1",
        target="completeness",
        any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"),
        cursor=p1.next_cursor,
        limit=2,
    )
    assert [m.sample_id for m in p1.items + p2.items] == ["s1", "s2", "s3"]
    assert p2.next_cursor is None

    trusted = task.samples.query(ref="ss-1", target="completeness", trust="TRUSTED")
    assert [m.sample_id for m in trusted.items] == ["s3", "s4"]

    # Target isolation within same sample set
    sent = task.samples.query(ref="ss-1", target="sentiment")
    assert [m.sample_id for m in sent.items] == ["s1"]

    # Missing ref must raise ObjectNotFoundError (never return empty page!)
    with pytest.raises(ObjectNotFoundError):
        task.samples.query(ref="nonexistent-ss", target="completeness")


def test_sample_set_corruption_checks(storage: _MeteredAuthStorage) -> None:
    repo = Repository(storage, "corrupt-ss-task", extra_types=EXTRA_TYPES)
    # Sample set with members=None cannot be queried
    ss_no_members = _SampleSetResult(
        snapshot_ref="v1",
        split="train",
        policy_version="p1",
        source_refs=(),
        counts={},
        unique_samples=0,
        coverage={},
        unavailable_checks=(),
        members=None,
        ref="ss-none",
    )
    # Sample set with conflicting duplicate (sample_id, target)
    ss_conflict = _SampleSetResult(
        snapshot_ref="v1",
        split="train",
        policy_version="p1",
        source_refs=(),
        counts={},
        unique_samples=1,
        coverage={},
        unavailable_checks=(),
        members=(
            _SampleMembership("s1", "completeness", "TRUSTED", frozenset({"BOUNDARY"}), ()),
            _SampleMembership("s1", "completeness", "SUSPECT", frozenset({"SUSPECTED_LABEL"}), ()),
        ),
        ref="ss-conflict",
    )
    repo.root["samples"]["ss-none"] = repo.put(ss_no_members)
    repo.root["samples"]["ss-conflict"] = repo.put(ss_conflict)
    repo.commit(0)

    task = load_task(storage, "corrupt-ss-task", extra_types=EXTRA_TYPES)
    with pytest.raises(StorageCorruptionError, match="missing members"):
        task.samples.query(ref="ss-none", target="completeness")
    with pytest.raises(StorageCorruptionError, match="Conflicting duplicate"):
        task.samples.query(ref="ss-conflict", target="completeness")


def test_cursor_binding_rejects_mismatched_task_revision_scope_and_filters(
    storage: _MeteredAuthStorage,
) -> None:
    _seed_rich_task(storage, "book-reviews")
    _seed_rich_task(storage, "other-task")

    task_r1 = load_task(storage, "book-reviews", extra_types=EXTRA_TYPES)
    sample_p1 = task_r1.samples.query(
        ref="ss-1", target="completeness", any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"), limit=1
    )
    assert sample_p1.next_cursor is not None

    # Mismatched filter (changed any_tags / target / all_tags)
    with pytest.raises(CursorError):
        task_r1.samples.query(
            ref="ss-1",
            target="completeness",
            any_tags=("SUSPECTED_LABEL",),
            cursor=sample_p1.next_cursor,
            limit=1,
        )
    with pytest.raises(CursorError):
        task_r1.samples.query(
            ref="ss-1",
            target="sentiment",
            any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"),
            cursor=sample_p1.next_cursor,
            limit=1,
        )

    # Mismatched scope (samples.query cursor passed to runs.list)
    with pytest.raises(CursorError):
        task_r1.runs.list(cursor=sample_p1.next_cursor, limit=1)

    # Mismatched task_id
    other_task = load_task(storage, "other-task", extra_types=EXTRA_TYPES)
    with pytest.raises(CursorError):
        other_task.samples.query(
            ref="ss-1",
            target="completeness",
            any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"),
            cursor=sample_p1.next_cursor,
            limit=1,
        )

    # Mismatched revision after a new commit advances revision to 2
    repo = Repository(storage, "book-reviews", extra_types=EXTRA_TYPES)
    repo.root["active"] = None
    assert repo.commit(1) == 2
    task_r2 = load_task(storage, "book-reviews", extra_types=EXTRA_TYPES)
    with pytest.raises(CursorError):
        task_r2.samples.query(
            ref="ss-1",
            target="completeness",
            any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"),
            cursor=sample_p1.next_cursor,
            limit=1,
        )

    # Result records cursor bound to candidate_id
    opt_view = task_r1.results.get("run-opt")
    rec_p1 = opt_view.records(candidate_id="0", limit=2)
    with pytest.raises(CursorError):
        opt_view.records(candidate_id="1", cursor=rec_p1.next_cursor, limit=2)

    # Malformed cursor and invalid limit
    with pytest.raises(CursorError):
        task_r1.runs.list(cursor="not-a-valid-cursor")
    with pytest.raises(ValueError):
        task_r1.runs.list(limit=0)
    with pytest.raises(ValueError):
        task_r1.runs.list(limit=True)  # type: ignore[arg-type]


def test_task_handle_lazy_reads_and_list_tasks(storage: _MeteredAuthStorage) -> None:
    """SprintEngine without gateway lists tasks, filters internal model catalog, and reads lazily."""
    _seed_rich_task(storage, "alpha-task")
    _seed_rich_task(storage, "beta-task")

    engine = SprintEngine(storage=storage)
    profile = ModelProfile(profile_id="catalog-p1", endpoint_id="ep-ro", model="gpt-4o-mini")
    engine.models.register(profile)

    # Internal model catalog task ID is forbidden for user tasks and excluded from list().
    with pytest.raises(ValueError, match="reserved"):
        engine.tasks.get("__sprint_models__")

    listed = engine.tasks.list(limit=10)
    assert "__sprint_models__" not in listed.items
    assert set(listed.items) == {"alpha-task", "beta-task"}

    # Read-only engine without gateway opens lazy revision-pinned Task handle (zero object pre-reads).
    reads_before = storage.object_reads
    handle = engine.tasks.get("alpha-task")
    assert handle.task_id == "alpha-task"
    assert handle.revision == 1
    assert storage.object_reads == reads_before
    assert handle.refresh().revision == 1
    assert engine.models.get("catalog-p1") == profile

