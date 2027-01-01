"""Seal validation rows and verify each historical source before reuse or diagnosis."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from .._contracts import Dataset, EvaluationDataset, Program
from .._evaluation import SampleEvaluator, prediction_input_from_record
from .._persistence import Repository
from ..assets import ClassificationSpec
from ..diagnostics import EvidenceSource
from ..evidence import SearchEvidence, _validate_record_shape, _verify_report_summary
from ..metrics import EvaluationAccumulator, EvaluationReport, records_digest
from ..results import OptimizationResult, PredictionRecord, SearchCandidate, SearchResult
from ..sample_sets import _parse_search_ref
from ..storage import CommitConflictError, ObjectNotFoundError, StorageCorruptionError
from ..tasks import RunRecord


def require_unbound(repo: Repository, section: str, key: str) -> None:
    if key in repo.root.get(section, {}):
        raise CommitConflictError(repo.task_id, key, f"{section} key already bound: {key}")


def _entry(repo: Repository, section: str, key: str) -> Any:
    ref = repo.root.get(section, {}).get(key)
    if ref is None:
        raise ObjectNotFoundError(repo.task_id, f"{section}:{key}")
    return repo.get(ref)


def _unchanged(repo: Repository, original: Repository, section: str, key: str) -> None:
    if repo.root[section][key] != original.root.get(section, {}).get(key):
        raise ValueError(f"Historical {section} binding changed for {key!r}")


def _load_sealed_search(
    repo: Repository,
    run_id: str,
    run: RunRecord,
    *,
    sealed: Repository | None = None,
) -> SearchResult | None:
    partial = run.partial
    if partial is None:
        return None
    inline = getattr(partial, "search", None)
    search_ref = getattr(partial, "search_ref", None)
    if inline is not None:
        if search_ref is not None:
            return None
        if sealed is not None and run_id in sealed.root.get("sealed_searches", {}):
            return None
        if not isinstance(inline, SearchResult) or inline.run_id != run_id:
            return None
        return inline
    if search_ref is None or type(search_ref) is not str or not search_ref.strip():
        return None
    bound_ref = repo.root.get("sealed_searches", {}).get(run_id)
    if bound_ref is None or bound_ref != search_ref:
        return None
    if sealed is not None and sealed.root.get("sealed_searches", {}).get(run_id) != bound_ref:
        return None
    search = repo.get(bound_ref)
    if not isinstance(search, SearchResult) or search.run_id != run_id:
        return None
    return search


def load_program_bundle(
    repo: Repository, program_id: str, *, original: Repository | None = None
) -> tuple[Program, ClassificationSpec]:
    prog = _entry(repo, "programs", program_id)
    if not isinstance(prog, Program) or prog.program_id != program_id:
        raise StorageCorruptionError(f"Program identity mismatch for {program_id!r}")
    spec = _entry(repo, "specs", prog.spec_id)
    if (
        not isinstance(spec, ClassificationSpec)
        or spec.spec_id != prog.spec_id
        or spec.spec_digest != prog.spec_digest
    ):
        raise StorageCorruptionError(f"Program {program_id!r} spec_id or spec_digest mismatch")
    if original is not None:
        _unchanged(repo, original, "programs", program_id)
        _unchanged(repo, original, "specs", prog.spec_id)
    return prog, spec


def _history(
    repo: Repository, run_id: str, version: str, *, search: bool
) -> tuple[RunRecord, Any, ClassificationSpec, Repository]:
    """Check provenance against immutable roots, not just self-consistent current aliases."""
    run = _entry(repo, "runs", run_id)
    meta = _entry(repo, "run_metadata", run_id)
    modes = ("search", "run") if search else ("evaluate",)
    if (
        not isinstance(run, RunRecord)
        or run.run_id != run_id or meta.run_id != run_id
        or run.mode not in modes
        or run.dataset_version != version or meta.dataset_version != version
        or run.program_id != meta.program_id
        or type(run.revision) is not int or not 0 < run.revision < repo.revision
    ):
        raise ValueError("Mismatched evidence run, program_id or dataset_version")
    if search:
        revision = repo._storage.find_commit(repo.task_id, f"seal-search:{run_id}")
        if revision is None or not run.revision < revision <= repo.revision:
            raise ValueError("Missing historical evidence seal")
        sealed = Repository(repo._storage, repo.task_id, revision)
        if run.status == "SUCCEEDED":
            _evidence_finish(repo, run, revision)
        elif (
            run.status not in ("FAILED", "CANCELLED", "INTERRUPTED", "RUNNING")
            or run_id in repo.root["results"] or run.result_ref is not None
        ):
            raise ValueError("Unconfirmed evidence run")
        _verify_search_models(repo, sealed, run_id, meta)
    else:
        sealed = _evidence_finish(repo, run, run.revision)
    original = Repository(repo._storage, repo.task_id, run.revision)
    _unchanged(repo, original, "datasets", version)
    sealed_run = _entry(sealed, "runs", run_id)
    if (
        not isinstance(sealed_run, RunRecord)
        or sealed_run.run_id != run_id or sealed_run.revision != run.revision
        or sealed_run.program_id != run.program_id or sealed_run.mode != run.mode
        or sealed_run.dataset_version != version or sealed_run.request_key != run.request_key
    ):
        raise ValueError("Mismatched historical run binding")
    if search:
        if (
            sealed.root["active"] != run_id
            or sealed_run.status != "RUNNING"
            or _load_sealed_search(sealed, run_id, sealed_run) is None
        ):
            raise ValueError("Invalid historical search seal")
        if getattr(sealed_run.partial, "search_ref", None) is not None and (
            repo.root.get("sealed_searches", {}).get(run_id)
            != sealed.root.get("sealed_searches", {}).get(run_id)
        ):
            raise ValueError(f"Historical sealed_searches binding changed for {run_id!r}")

    if not run.program_id:
        raise ValueError("Missing historical program_id")
    program, spec = load_program_bundle(repo, run.program_id, original=original)
    if (
        program.spec_id != meta.spec_id
        or (search or meta.spec_digest is not None) and program.spec_digest != meta.spec_digest
        or program.model_id != meta.model_id
        or not meta.model_fingerprint
    ):
        raise ValueError("Historical spec, model_id or model_fingerprint mismatch")
    return run, meta, spec, sealed


def _evidence_finish(repo: Repository, run: RunRecord, after_revision: int) -> Repository:
    """Evidence uses today's alias, so it must still name the original result."""
    finished = verified_finish(repo, run, after_revision)
    if run.run_id not in repo.root["results"]:
        raise ValueError("Unconfirmed evidence result")
    _unchanged(repo, finished, "results", run.run_id)
    return finished


def verified_finish(repo: Repository, run: RunRecord, after_revision: int) -> Repository:
    """Prove the active RUNNING → SUCCEEDED transition independently of later result aliases."""
    run_id = run.run_id
    revision = repo._storage.find_commit(repo.task_id, f"finish:{run_id}")
    if type(revision) is not int or not after_revision < revision <= repo.revision:
        raise ValueError("Missing historical evidence finish")
    finished = Repository(repo._storage, repo.task_id, revision)
    if (
        run.status != "SUCCEEDED" or run.result_ref != run_id
        or run_id not in finished.root["results"] or finished.root["active"] is not None
    ):
        raise ValueError("Unconfirmed evidence result")
    # The content-addressed RunRecord binds the entire successful run, including request_key.
    _unchanged(repo, finished, "runs", run_id)
    # An arbitrary later commit named finish:<id> cannot revive a failed worker.
    before = Repository(repo._storage, repo.task_id, revision - 1)
    previous_ref = before.root["runs"].get(run_id)
    previous = before.get(previous_ref) if previous_ref else None
    if (
        not isinstance(previous, RunRecord)
        or before.root["active"] != run_id or previous.status != "RUNNING"
        or previous.run_id != run_id or previous.request_key != run.request_key
        or previous.mode != run.mode or previous.program_id != run.program_id
        or previous.dataset_version != run.dataset_version
        or previous.revision != run.revision or run_id in before.root["results"]
    ):
        raise ValueError("Invalid evidence finish transition")
    return finished


def _verify_search_models(repo: Repository, sealed: Repository, run_id: str, meta: Any) -> None:
    original = _entry(sealed, "run_metadata", run_id)
    for model_id, fingerprint, original_id, original_fp in (
        (
            meta.model_id,
            meta.model_fingerprint,
            original.model_id,
            original.model_fingerprint,
        ),
        (
            meta.reflection_model_id,
            meta.reflection_model_fingerprint,
            original.reflection_model_id,
            original.reflection_model_fingerprint,
        ),
    ):
        if not model_id or not fingerprint or (model_id, fingerprint) != (original_id, original_fp):
            raise ValueError("Search model role differs from its sealed binding")


def _score_rows(
    rows: tuple[PredictionRecord, ...],
    candidate_id: str,
    partition: EvaluationDataset,
    evaluator: SampleEvaluator,
    *,
    profile_id: str | None,
) -> tuple[PredictionRecord, ...]:
    """Offline rescoring using the real split, normalized fields and the original sample policy."""
    if not isinstance(rows, tuple) or not rows or len(rows) != len(partition.examples):
        raise ValueError("Incomplete evidence rows")
    by_id = {}
    for row in rows:
        _validate_record_shape(row, candidate_id)
        if row.sample_id in by_id:
            raise ValueError("Duplicate sample_id in evidence")
        by_id[row.sample_id] = row
    ordered = []
    for example in partition.examples:
        if example.sample_id not in by_id:
            raise ValueError("Evidence sample_id coverage mismatch")
        row = by_id.pop(example.sample_id)
        if profile_id is not None and row.signals and any(
            signal.profile_id != profile_id for signal in row.signals.values()
        ):
            raise ValueError("Prediction signal profile_id mismatch")
        prediction = prediction_input_from_record(row, evaluator.targets)
        recomputed = evaluator.evaluate(
            example, prediction.prediction, status=prediction.status,
            candidate_id=candidate_id, signals=prediction.signals,
        )
        # Call identifiers are provenance, not input to scoring.
        if replace(recomputed, call_ids=row.call_ids) != row:
            raise ValueError("Evidence gold, signals, target_scores or score mismatch")
        ordered.append(row)
    return tuple(ordered)


def _check_scores(actual: Mapping[str, float], expected: Mapping[str, float]) -> None:
    if (
        not isinstance(actual, Mapping) or actual != expected
        or any(type(value) not in (int, float) for value in actual.values())
    ):
        raise ValueError("Validation sample or objective score mismatch")


def _verify_candidate(
    candidate: SearchCandidate, rows: tuple[PredictionRecord, ...],
    dataset: Dataset, evaluator: SampleEvaluator, profile_id: str,
) -> tuple[PredictionRecord, ...]:
    checked = _score_rows(
        rows, candidate.candidate_id, dataset.partition("validation"), evaluator,
        profile_id=profile_id,
    )
    _check_scores(candidate.validation_sample_scores, {r.sample_id: r.score for r in checked})
    mean = sum(r.score for r in checked) / len(checked)
    if type(candidate.validation_score) not in (int, float) or candidate.validation_score != mean:
        raise ValueError("Validation mean score mismatch")
    # GEPA averages each objective over applicable samples only; absent is not zero.
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in checked:
        for name, value in evaluator.objectives(row).items():
            totals[name] = totals.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + 1
    _check_scores(candidate.objective_scores, {k: v / counts[k] for k, v in totals.items()})
    return checked


def stage_validation(
    repo: Repository, search: SearchResult, dataset: Dataset, run_id: str
) -> dict[str, str]:
    """Only stage references; the caller publishes them with the sealed search."""
    rows = search.validation_records
    ids = {c.candidate_id for c in search.candidates}
    if (
        search.run_id != run_id
        or search.validation_dataset_version != dataset.version
        or rows is None
        or not ids or search.candidates[0].candidate_id != "0"
        or set(rows) != ids
        or len(ids) != len(search.candidates)
    ):
        raise ValueError("Incomplete or mismatched search validation capture")
    definition = repo.get(repo.root["definition"])
    evaluator = SampleEvaluator(definition.targets, definition.evaluation)
    meta = _entry(repo, "run_metadata", run_id)
    refs: dict[str, str] = {}
    digests: dict[str, str] = {}
    for candidate in search.candidates:
        cid = candidate.candidate_id
        key = f"{run_id}:{cid}"
        require_unbound(repo, "validation_records", key)
        records = _verify_candidate(candidate, rows[cid], dataset, evaluator, meta.model_id)
        digests[cid] = records_digest(records)
        refs[key] = repo.put(records)
    repo.root.setdefault("validation_records", {}).update(refs)
    return digests


def load_validation(
    repo: Repository, search: SearchResult, candidate_id: str
) -> tuple[PredictionRecord, ...]:
    key = f"{search.run_id}:{candidate_id}"
    ref = repo.root.get("validation_records", {}).get(key)
    candidate = next((c for c in search.candidates if c.candidate_id == candidate_id), None)
    if not ref or candidate is None:
        raise ObjectNotFoundError(
            repo.task_id, key, f"Search validation predictions unavailable for {key!r}"
        )
    records = repo.get(ref)
    if (
        not isinstance(records, tuple)
        or len(records) != len(candidate.validation_sample_scores)
        or not all(isinstance(r, PredictionRecord) and r.candidate_id == candidate_id for r in records)
        or {r.sample_id: r.score for r in records} != candidate.validation_sample_scores
    ):
        raise StorageCorruptionError(f"Inconsistent validation records for {key!r}")
    return records


def _inputs(
    repo: Repository, version: str, dataset: Dataset | None, evaluator: SampleEvaluator | None
) -> tuple[Dataset, SampleEvaluator]:
    if dataset is None:
        dataset = _entry(repo, "datasets", version)
    if not isinstance(dataset, Dataset) or dataset.version != version:
        raise ValueError("Evidence dataset_version mismatch")
    if evaluator is None:
        definition = repo.get(repo.root["definition"])
        evaluator = SampleEvaluator(definition.targets, definition.evaluation)
    return dataset, evaluator


def report_evidence(
    repo: Repository, ref: str, version: str, split: str, *,
    dataset: Dataset | None = None, evaluator: SampleEvaluator | None = None,
    baseline: bool = False,
) -> EvidenceSource:
    """Resolve verified independent evaluation reports only (no persisted replay)."""
    run_id = ref
    cid = None
    prefix, _, suffix = ref.rpartition(":")
    if prefix and prefix in repo.root["runs"] and f"{prefix}:{suffix}" in repo.root.get("records", {}):
        if ref in repo.root["runs"]:
            raise ValueError("Ambiguous run and candidate reference")
        if not baseline:
            run_id, cid = prefix, suffix
    run, meta, spec, sealed = _history(repo, run_id, version, search=False)
    if baseline and (run.mode != "evaluate" or split != "validation"):
        raise ValueError("Baseline requires successful validation evaluation")
    report = _entry(repo, "results", run_id)
    if (
        not isinstance(report, EvaluationReport)
        or report.run_id != run_id or report.dataset_version != version
        or report.split != split or meta.split != split
        or report.prediction_source != "program"
        or cid is not None and report.candidate_id != cid
        or report.candidate_id != spec.candidate_id
        or report.search_run_id != spec.search_run_id
    ):
        raise ValueError("Evidence report run, candidate, prediction_source, split or version mismatch")
    key = f"{run_id}:{report.candidate_id}"
    rows = _entry(repo, "records", key)
    if report.records is not None and report.records != rows:
        raise ValueError("Conflicting embedded and external evidence")
    digest = records_digest(rows)
    if report.records_digest != digest or meta.records_digest != digest:
        raise ValueError("Evaluation records_digest mismatch")
    dataset, evaluator = _inputs(repo, version, dataset, evaluator)
    checked = _score_rows(
        rows, report.candidate_id, dataset.partition(split), evaluator,
        profile_id=meta.model_id,
    )
    accumulator = EvaluationAccumulator(evaluator.targets)
    accumulator.update(checked)
    stats = accumulator.finalize(records=checked)
    _verify_report_summary(report, stats, (run_id, report.candidate_id))
    metrics = {metric.name: metric.compute(stats) for metric in evaluator.evaluation.additional_metrics}
    if report.custom_metrics != metrics or set(report.targets) != set(stats.targets):
        raise ValueError("Evidence metric or target mismatch")
    _unchanged(repo, sealed, "run_metadata", run_id)
    return EvidenceSource(
        report=report, records=checked, source_ref=key, family_id=meta.family_id,
        seen_sample_ids=meta.seen_sample_ids, program_id=meta.program_id,
        model_fingerprint=meta.model_fingerprint,
    )


def _sealed_search(
    repo: Repository, run_id: str, version: str, require_success: bool, *, capture: bool = True
) -> tuple[SearchResult, Any, Repository]:
    run, meta, _, sealed = _history(repo, run_id, version, search=True)
    if meta.split != ("test" if run.mode == "run" else "validation"):
        raise ValueError("Invalid search run split")
    if run.status == "SUCCEEDED":
        result = _entry(repo, "results", run_id)
        if (run.mode == "run") != isinstance(result, OptimizationResult):
            raise ValueError("Search result mode mismatch")
        search = result.search if isinstance(result, OptimizationResult) else result
    elif require_success:
        raise ValueError("Baseline requires a successful search")
    else:
        # A later test failure does not revoke an already committed diagnostic source.
        search = _load_sealed_search(repo, run_id, run, sealed=sealed)
    if not isinstance(search, SearchResult) or search.run_id != run_id:
        raise ObjectNotFoundError(repo.task_id, run_id, "Sealed search unavailable")
    if capture and search.validation_dataset_version is None:
        raise ObjectNotFoundError(repo.task_id, run_id, "Search validation predictions unavailable")
    if (
        search.validation_dataset_version not in (version, None) or search.validation_records is not None
        or search.baseline_id != "0" or not search.candidates or search.baseline.candidate_id != "0"
    ):
        raise ValueError("Sealed search validation identity mismatch")
    return search, meta, sealed


def _candidate(search: SearchResult, cid: str) -> SearchCandidate:
    matches = [c for c in search.candidates if c.candidate_id == cid]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous search candidate")
    return matches[0]


def _candidate_bundle(
    repo: Repository, sealed: Repository, candidate: SearchCandidate, run_id: str, meta: Any,
) -> Program:
    cid = candidate.candidate_id
    key = f"{run_id}:{cid}"
    prog_id = f"prog:{key}"
    prog, spec = load_program_bundle(repo, prog_id, original=sealed)
    seed_prog, _ = load_program_bundle(sealed, meta.program_id)
    if (
        candidate.program_id != prog_id or spec.spec_id != f"spec:{key}"
        or spec.search_run_id != run_id or spec.candidate_id != cid
        or prog.model_id != meta.model_id
        or prog.inference != seed_prog.inference
        or cid == "0" and prog.spec_digest != meta.spec_digest
    ):
        raise ValueError("Search candidate program_id, spec or model binding mismatch")
    return prog


def search_evidence(
    repo: Repository, refs: tuple[str, ...], version: str, *,
    dataset: Dataset | None = None, evaluator: SampleEvaluator | None = None,
    require_success: bool = False,
) -> tuple[SearchEvidence, ...]:
    # Decode a run's complete candidate score table just once, even for many references.
    dataset, evaluator = _inputs(repo, version, dataset, evaluator)
    searches: dict[str, tuple[SearchResult, Any, Repository]] = {}
    sources = []
    for ref in refs:
        run_id, cid = _parse_search_ref(ref)
        if ref in repo.root["runs"] or ref in repo.root["results"]:
            raise ValueError("Ambiguous search and run reference")
        if run_id not in searches:
            searches[run_id] = _sealed_search(repo, run_id, version, require_success)
        search, meta, sealed = searches[run_id]
        candidate = _candidate(search, cid)
        prog = _candidate_bundle(repo, sealed, candidate, run_id, meta)
        rows = load_validation(repo, search, cid)
        digest = records_digest(rows)
        original_meta = _entry(sealed, "run_metadata", run_id)
        if (
            meta.validation_records_digests.get(cid) != digest
            or original_meta.validation_records_digests.get(cid) != digest
        ):
            raise ValueError("Sealed search records_digest mismatch")
        records = _verify_candidate(candidate, rows, dataset, evaluator, prog.model_id)
        sources.append(
            SearchEvidence(
                run_id,
                cid,
                version,
                records,
                ref,
                program_id=prog.program_id,
                model_fingerprint=meta.model_fingerprint,
            )
        )
    return tuple(sources)
