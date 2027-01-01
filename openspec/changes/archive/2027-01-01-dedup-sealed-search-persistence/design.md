# Design: dedup-sealed-search-persistence

## Context

See `proposal.md` for motivation. Today:
- `_seal_search` (`workflows/optimization.py`) builds `PartialRunState(search=stripped_search, completed_reports=(), runtime_statistics=stripped_search.runtime_statistics)`, serializing `runtime_statistics.attempts` twice inside the same `RunRecord` (~388 KB for 199 attempts).
- Immediately afterward in `mode="search"`, `finish:<run_id>` persists `persisted_result` (byte-identical to `stripped_search`, ~198 KB) into `root["results"][run_id]`, creating a separate object blob because `RunRecord` and `SearchResult` have distinct content hashes.
- In `mode="run"`, every `_seal_report` commit re-embeds the full `sealed_search` (~198 KB) into `PartialRunState` once per evaluated candidate, and `_commit_terminal_failure` embeds it once more on failure/cancellation.

## Goals / Non-Goals

**Goals:**
- Persist `stripped_search` once as a content-addressed object (`obj:v2:<sha256>`) anchored in `root["sealed_searches"][run_id]`.
- Eliminate both intra-`PartialRunState` duplication (`runtime_statistics` embedded twice) and cross-commit duplication (`seal-search` vs `seal-report` vs `finish`).
- Keep `task.runs.get(run_id).partial.search` and `partial.runtime_statistics` completely transparent for callers and backwards-compatible with existing Schema v2 tasks containing inline `PartialRunState.search`.

**Non-Goals:**
- Changing `OptimizationResult` dataclass fields or eliminating `seal-search` as a distinct commit boundary.
- Breaking Schema v2 wire compatibility (`INV-003`).

## Decisions

1. **Add `"sealed_searches"` to `OPTIONAL_ROOT_MAP_KEYS` in `_persistence.py`**
   - Rationale: Follows the exact pattern of `"records"`, `"validation_records"`, and `"run_metadata"`. Putting sealed search refs in the root catalog keeps them reachable under `collect_root_refs()`, verified before CAS commit by `_verify_new_refs_readable()`, protected from non-`SUCCEEDED` leakage into `root["results"]` (`INV-004`), and guarded by `require_unbound(repo, "sealed_searches", run_id)` before reservation and at sealing.
   - Alternative considered: Store sealed search inside `root["results"]` during `SEALING`; rejected because `INV-004` strictly forbids non-`SUCCEEDED` runs from appearing in `root["results"]`.

2. **Add additive field `search_ref: str | None = None` to `PartialRunState`**
   - Rationale: Makes `PartialRunState` self-describing (distinguishing pre-seal `search=None, search_ref=None` from ref-backed `search=None, search_ref="obj:v2:..."`) and enables `_history` in `validation.py` to assert `sealed_run.partial.search_ref == sealed.root["sealed_searches"][run_id]`. Default `None` guarantees backwards-compatible decoding of legacy inline `PartialRunState` payloads via `Codec._decode` and passes `wire_guard.diff_wire_baseline` as a non-breaking additive change.

3. **Keep `finish:<run_id>` writing `repo.put(persisted_result)` unchanged so CAS deduplicates automatically**
   - Rationale: In `mode="search"`, `persisted_result` is byte-identical to `stripped_search`, so `encode_object_envelope` computes the exact same `obj:v2:<sha256>` ref; `TaskStorage.put_object` is idempotent on identical bytes (`storage.py`), resulting in zero duplicate bytes stored. `root["sealed_searches"][run_id]` stays immutable (append-only, matching `INV-004` and historical proof verification).

4. **Hydrate `partial.search` transparently in `TaskRuns._load_run` (`tasks.py`) and dual-read in `validation.py`**
   - Rationale: When `obj.partial is not None` and `obj.partial.search is None` and `obj.partial.search_ref is not None`, `TaskRuns._load_run` reads `sealed_searches[run_id]` via `self._view._read_reachable("sealed_searches", run_id, ref)`, validates `ref == obj.partial.search_ref` and `isinstance(search, SearchResult) and search.run_id == run_id`, and returns `dataclasses.replace(obj, partial=dataclasses.replace(obj.partial, search=search, runtime_statistics=obj.partial.runtime_statistics or search.runtime_statistics))`. For `SUCCEEDED` runs, `obj.partial is None`, so zero extra reads occur.
   - In `workflows/validation.py`, add a small helper `_load_sealed_search(repo, run_id, run)` used by both `_history` and `_sealed_search`: accepts legacy inline `run.partial.search` OR resolves `run.partial.search_ref` against `repo.root.get("sealed_searches", {}).get(run_id)` (and verifies `_unchanged(repo, sealed, "sealed_searches", run_id)` when ref-backed).

5. **Update the two white-box tests reading raw `repo.get(repo.root["runs"]["s"]).partial.search`**
   - Rationale: `test_baseline_reuse.py:311` and `test_execution_bindings.py:159` construct a forged `OptimizationResult` from a failed run's sealed search by reading raw `Repository` directly instead of `task.refresh().runs.get("s")`. Updating those two test helper reads to use `task.refresh().runs.get("s")` (or resolve via `sealed_searches`) keeps the test intent identical while verifying real ref-backed persistence.

## Blast Radius

| Module ID | Allowed Dependencies | Affected Files | Primary Tests |
| --- | --- | --- | --- |
| `storage` | `[]` | `_persistence.py`, `tasks.py` | `tests/unit/test_storage.py`, `tests/unit/test_storage_codec.py`, `tests/unit/test_storage_queries.py` |
| `engine` | `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization` | `_managed.py`, `workflows/optimization.py`, `workflows/validation.py` | `tests/workflows/test_persisted.py`, `tests/workflows/test_managed.py`, `tests/workflows/test_baseline_reuse.py`, `tests/workflows/test_execution_bindings.py` |

- **Circular imports (Issue #11)**: Zero new cross-module imports (`storage` stays at `allowed_dependencies: []`; `tasks.py` already lives in `storage` and validates `PartialRunState` duck-typed via `getattr` / `isinstance(..., SearchResult)` without importing `_managed.py`!).
- **File size (Issue #12)**: `_persistence.py` (+1 token in `OPTIONAL_ROOT_MAP_KEYS`), `tasks.py` (+~20 LOC), `_managed.py` (+~10 LOC), `optimization.py` (+~15 LOC), `validation.py` (+~20 LOC) — minimal delta across existing files.

## Invariant & Compatibility Matrix

| Invariant | Impact | Enforcement |
| --- | --- | --- |
| `INV-003` | Additive Schema v2 root key `"sealed_searches"` and defaulted field `PartialRunState.search_ref = None`; regenerate `wire-types-v1.json` without `--allow-breaking-wire-change` | `harness:wire-types-v1`, `tests/unit/test_storage_codec.py` |
| `INV-004` | Pre-reservation collision check on `sealed_searches`; `CommitUnconfirmed` and append-only checks preserved | `tests/workflows/test_persisted.py`, `tests/workflows/test_managed.py`, `tests/workflows/test_baseline_reuse.py` |
| `INV-005` | Cancellation after `seal-search` preserves hydrated `partial.search`; cancellation during capture staging leaves `sealed_searches` unbound and `partial.search is None` | `tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py` |
| `INV-008` / `INV-009` / `INV-013` | `_history` and `_sealed_search` verify `sealed_searches[run_id]` immutability and identity | `tests/workflows/test_baseline_reuse.py`, `tests/workflows/test_execution_bindings.py` |
| `INV-011` | Zero new `storage -> engine` imports; `tasks.py` uses `SearchResult` (in `storage`) and `dataclasses.replace` without importing `_managed` | `import-linter`, `griffe:api-snapshot`, `packaging-verify` |
| `INV-012` | Finish snapshot redelivery unchanged | `tests/workflows/test_execution_bindings.py` |

## Risks / Trade-offs

- [`tasks.py` must not import `PartialRunState` from `_managed.py`] → `storage` has `allowed_dependencies: []`. In `TaskRuns._load_run`, detect ref-backed partial state via `obj.partial is not None and dataclasses.is_dataclass(obj.partial) and getattr(obj.partial, "search", None) is None and getattr(obj.partial, "search_ref", None) is not None` and check `isinstance(search, SearchResult)` (already in `storage/results.py`).
- [`mode="run"` `OptimizationResult` still nests `search` + aggregate `runtime_statistics`] → Intentionally out of scope to keep `OptimizationResult` public schema untouched; `SEALING` and `seal-report` duplication is fully eliminated.

## Verification

```sh
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
uv run --directory packages/engine python ../../tools/harness/cli.py generate
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
