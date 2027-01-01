# Tasks

## 1. Storage Schema and Transparent Hydration (`storage`)

- [x] 1.1 Add `"sealed_searches"` to `OPTIONAL_ROOT_MAP_KEYS` in `packages/engine/src/sprint/engine/_persistence.py` (preserving `collect_root_refs` and `_verify_new_refs_readable` enforcement, `INV-003`, `INV-004`).
- [x] 1.2 Update `TaskRuns._load_run` in `packages/engine/src/sprint/engine/tasks.py` to transparently hydrate `partial.search` (and fallback `partial.runtime_statistics`) from `sealed_searches[run_id]` via `_read_reachable` when `obj.partial` is a ref-backed dataclass (`search is None and search_ref is not None`), validating `ref == search_ref` and `isinstance(search, SearchResult) and search.run_id == run_id` without importing `_managed.py` (`INV-004`, `INV-011`).

## 2. Ref-Backed Sealing, Failure Recovery, and Historical Proof (`engine`)

- [x] 2.1 Add optional additive field `search_ref: str | None = None` to `PartialRunState` in `packages/engine/src/sprint/engine/_managed.py` and update `_commit_terminal_failure` to accept `sealed_search_ref` so failure/cancellation records store `search=None, search_ref=sealed_search_ref` instead of re-inlining `SearchResult` (`INV-003`, `INV-005`).
- [x] 2.2 Update `workflows/optimization.py` to check `validation.require_unbound(repo, "sealed_searches", run_id)` before reservation and at `_seal_search`, persist `stripped_search` once into `repo.root.setdefault("sealed_searches", {})[run_id] = search_ref`, and store `PartialRunState(search=None, search_ref=search_ref, completed_reports=..., runtime_statistics=...)` (omitting duplicate `runtime_statistics` in `_seal_search` and omitting inline `search` in `_seal_report`) so `finish` in `mode="search"` deduplicates via identical content-addressed `obj:v2:<sha256>` (`INV-004`, `INV-005`, `INV-012`).
- [x] 2.3 Update `_history` and `_sealed_search` in `packages/engine/src/sprint/engine/workflows/validation.py` via a shared helper to resolve both ref-backed `sealed_searches[run_id]` (verifying `sealed_run.partial.search_ref == sealed.root["sealed_searches"][run_id]` and immutability) and legacy inline `PartialRunState.search` (`INV-004`, `INV-008`, `INV-009`, `INV-013`).

## 3. Tests and Generated Views (`storage`, `engine`)

- [x] 3.1 Update direct raw-repository reads in `packages/engine/tests/workflows/test_baseline_reuse.py` and `packages/engine/tests/workflows/test_execution_bindings.py` to use `task.refresh().runs.get("s")` (or `sealed_searches`), and add regression tests in `packages/engine/tests/workflows/test_persisted.py` and `packages/engine/tests/unit/test_storage_codec.py` verifying: (a) `mode="search"` `sealed_searches[run_id] == results[run_id]` with small `SEALING` `RunRecord` and zero duplicate `SearchResult` blobs; (b) `mode="run"` `seal-report` does not re-inline `SearchResult`; (c) `CommitUnconfirmed` and post-seal crash/cancel recovery preserve `view.runs.get(run_id).partial.search`; (d) legacy inline `PartialRunState` payloads still decode cleanly; (e) pre-reservation collision on `sealed_searches` is rejected (`INV-003`, `INV-004`, `INV-005`, `INV-013`).
- [x] 3.2 Regenerate `architecture/generated/*` via `uv run --directory packages/engine python ../../tools/harness/cli.py generate` (verifying non-breaking additive update with zero `--allow-breaking-wire-change` flag).

## 4. Final Verification

- [x] 4.1 Run full engine and harness checks (`uv run --directory packages/engine ruff check src tests examples`, `mypy src`, `pytest`, `lint-imports`, `python tests/packaging/verify.py`, `python ../../tools/harness/cli.py check`, `pytest ../../tools/harness/tests -v`) and verify all exit 0 with zero drift.

## Workflow follow-up

- Run independent audit (`sprint-auditor`) on the PR 2 diff and resolve any findings.
- Run `sprint-view-sync` and archive `openspec/changes/dedup-sealed-search-persistence` before merging PR 2.
