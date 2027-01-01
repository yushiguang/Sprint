# Proposal: dedup-sealed-search-persistence

## Why

During a 200-call search (`15bfcade`), `commit=seal-search:<run_id>` writes a ~388 KB `RunRecord` because `PartialRunState` embeds both the full `SearchResult` (~198 KB including `attempts`) and a duplicate top-level `runtime_statistics` (~198 KB), followed immediately by `finish:<run_id>` writing another ~198 KB `SearchResult` (~586 KB total, 3x bloat in append-only storage). In `mode="run"`, every `_seal_report` commit additionally re-embeds the full `SearchResult` once per evaluated candidate.

## What Changes

- Add an optional root catalog section `"sealed_searches"` to `OPTIONAL_ROOT_MAP_KEYS` in `_persistence.py`, keyed by `run_id` and pointing to the content-addressed `SearchResult` object ref (`obj:v2:<sha256>`), with pre-reservation collision checks (`require_unbound`).
- Add an optional additive field `search_ref: str | None = None` to `PartialRunState` (`_managed.py`).
- Update `_seal_search`, `_seal_report`, and `_commit_terminal_failure` (`workflows/optimization.py`, `_managed.py`) to persist `stripped_search` once under `sealed_searches[run_id]` and store `search=None, search_ref=search_ref` (and omit duplicate `runtime_statistics` during `SEALING`) in `PartialRunState`. Because `finish:<run_id>` in `mode="search"` writes byte-identical `persisted_result`, content-addressed `put_object` deduplicates it with zero extra storage bytes.
- Update `TaskRuns._load_run` (`tasks.py`) to transparently hydrate `partial.search` (and fallback `partial.runtime_statistics`) via reachable reads on `sealed_searches[run_id]` when `partial.search is None and partial.search_ref is not None`, preserving the existing `task.runs.get(run_id).partial` public API.
- Update `workflows/validation.py` (`_history`, `_sealed_search`) to verify and read both new `sealed_searches[run_id]` refs (anchored by `partial.search_ref`) and legacy inline `partial.search` payloads.
- Add regression tests verifying crash recovery, `SEALING -> finish` content-addressed dedup (single `SearchResult` blob, small `RunRecord`), and non-inflation across `seal-report`.

## Capabilities

### New Capabilities

### Modified Capabilities

- `task-management`: Persist sealed search snapshots once via content-addressed `sealed_searches` references in `PartialRunState`, eliminating duplicate inline serialization across `SEALING`, `EVALUATING`, and `finish` while preserving transparent `run.partial` reads and crash recovery.

## Impact

- **Affected modules**: `storage` (`_persistence.py`, `tasks.py`), `engine` (`_managed.py`, `workflows/optimization.py`, `workflows/validation.py`), plus `architecture/generated/wire-types-v1.json` and workflow/storage tests.
- **Impacted invariants**: `INV-003` (additive Schema v2 wire update; no removals/renames), `INV-004` (append-only CAS, `require_unbound`, `CommitUnconfirmed` recovery), `INV-005` (cancel after seal preserves partial), `INV-008` / `INV-009` / `INV-013` (sealed historical search verification), `INV-012` (finish snapshot redelivery).
- **Compatibility**: Non-breaking public API (`INV-011`) and non-breaking additive Schema v2 wire update (`INV-003`: adds optional root key `"sealed_searches"` and defaulted field `PartialRunState.search_ref = None`); backwards-compatible with existing Schema v2 tasks. Regenerate `architecture/generated/*` without `--allow-breaking-wire-change`.

## Non-goals

- Do NOT alter `OptimizationResult`'s public dataclass structure (its nested `search` and aggregate `runtime_statistics` remain unchanged).
- Do NOT remove the two-commit `seal-search` -> `finish` provenance boundary.
- Do NOT change baseline reuse matching (PR 1) or budget/gateway interruption semantics (PR 3).
