"""Store full search validation separately from independently evaluated predictions."""

from .._contracts import Dataset, Program
from .._persistence import Repository
from ..evidence import SearchEvidence
from ..results import OptimizationResult, PredictionRecord, SearchResult
from ..sample_sets import _parse_search_ref
from ..storage import ObjectNotFoundError, StorageCorruptionError


def stage_validation(
    repo: Repository, search: SearchResult, dataset: Dataset, run_id: str
) -> None:
    """Only stage references; the caller publishes them with the sealed search."""
    rows = search.validation_records
    ids = {c.candidate_id for c in search.candidates}
    sample_ids = {ex.sample_id for ex in dataset.validation}
    if (
        search.run_id != run_id
        or search.validation_dataset_version != dataset.version
        or rows is None
        or not ids
        or set(rows) != ids
        or len(ids) != len(search.candidates)
    ):
        raise ValueError("Incomplete or mismatched search validation capture")
    refs = {}
    for candidate in search.candidates:
        cid = candidate.candidate_id
        records = rows[cid]
        scores = candidate.validation_sample_scores
        if (
            set(scores) != sample_ids
            or len(records) != len(sample_ids)
            or {r.sample_id for r in records} != sample_ids
            or any(r.candidate_id != cid or r.score != scores[r.sample_id] for r in records)
        ):
            raise ValueError(f"Inconsistent validation predictions for candidate {cid!r}")
        refs[f"{run_id}:{cid}"] = repo.put(tuple(records))
    repo.root.setdefault("validation_records", {}).update(refs)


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


def _sealed_search(repo: Repository, run_id: str, version: str) -> SearchResult:
    run_ref = repo.root["runs"].get(run_id)
    if not run_ref:
        raise ObjectNotFoundError(repo.task_id, f"runs:{run_id}")
    run = repo.get(run_ref)
    result_ref = repo.root["results"].get(run_id)
    # A later test failure does not revoke an already committed search.
    result = repo.get(result_ref) if result_ref else getattr(run.partial, "search", None)
    search = result.search if isinstance(result, OptimizationResult) else result
    if not isinstance(search, SearchResult) or search.run_id != run_id:
        raise ObjectNotFoundError(repo.task_id, run_id, "Sealed search unavailable")
    if run.dataset_version != version:
        raise ValueError("Search evidence dataset_version does not match diagnostic dataset")
    if search.validation_dataset_version is None:
        raise ObjectNotFoundError(repo.task_id, run_id, "Search validation predictions unavailable")
    if search.validation_dataset_version != version:
        raise StorageCorruptionError("Sealed search validation version mismatch")
    return search


def search_evidence(
    repo: Repository, refs: tuple[str, ...], version: str
) -> tuple[SearchEvidence, ...]:
    # Decode a run's complete candidate score table just once, even for many references.
    searches: dict[str, SearchResult] = {}
    sources = []
    for ref in refs:
        run_id, cid = _parse_search_ref(ref)
        if run_id not in searches:
            searches[run_id] = _sealed_search(repo, run_id, version)
        records = load_validation(repo, searches[run_id], cid)
        candidate = next(c for c in searches[run_id].candidates if c.candidate_id == cid)
        prog_id = candidate.program_id
        model_digest: str | None = None
        if prog_id is not None:
            prog_ref = repo.root.get("programs", {}).get(prog_id)
            if prog_ref is not None:
                prog_obj = repo.get(prog_ref)
                if isinstance(prog_obj, Program):
                    model_digest = prog_obj.model_profile_digest
        sources.append(
            SearchEvidence(
                run_id,
                cid,
                version,
                records,
                ref,
                program_id=prog_id,
                model_profile_digest=model_digest,
            )
        )
    return tuple(sources)
