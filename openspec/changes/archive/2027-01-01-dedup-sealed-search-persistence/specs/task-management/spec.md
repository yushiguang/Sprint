# Spec Delta: task-management

## MODIFIED Requirements

### Requirement: Optimistic revision concurrency and safe commit recovery
Task mutations SHALL validate `expected_revision` via storage atomic CAS and persisted `active` exclusivity. Retries MUST reuse `run_id` with a new `ExecutionControl`, and `CommitUnconfirmed` MUST be reconciled via `resolve_commit`. Sealed `SearchResult` payloads MUST be stored once under `sealed_searches[run_id]` and referenced via `PartialRunState.search_ref`, with `task.runs.get(run_id).partial` transparently hydrating `partial.search` (`tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py`, `INV-004`, `INV-005`, `INV-012`).

#### Scenario: Unconfirmed commit reconciliation
- **Given** a mutating run encounters `CommitUnconfirmed`
- **When** the caller invokes `resolve_commit` with the original `run_id`
- **Then** the engine reconciles committed vs uncommitted state without duplicating the run or losing confirmed `partial` results readable from `task.runs.get(run_id).partial`.

#### Scenario: Content-addressed deduplication between SEALING and finish
- **Given** a `mode="search"` optimization run executed to completion
- **When** `_seal_search` commits `seal-search:<run_id>` and `finish:<run_id>` commits the final result
- **Then** `root["sealed_searches"][run_id]` and `root["results"][run_id]` resolve to the identical content-addressed `obj:v2:<sha256>` reference, the `SEALING` `RunRecord` object does not inline `SearchResult` or duplicate `runtime_statistics`, and `finish` writes zero duplicate `SearchResult` blobs.

#### Scenario: Hydrating partial search on failed or cancelled run after sealing
- **Given** a `mode="run"` optimization that commits `seal-search:<run_id>` and then fails or is cancelled during post-search test evaluation
- **When** a caller loads `run = task.runs.get(run_id)` or runs diagnostics against `search:<run_id>:0`
- **Then** `run.partial.search` is transparently hydrated from `sealed_searches[run_id]` with matching `candidates` and `runtime_statistics`, `seal-report` commits do not re-inline `SearchResult` per candidate, and historical seal verification accepts both `search_ref`-backed and legacy inline `PartialRunState.search` records.

#### Scenario: Concurrent mutation rejected between plan and execute
- **Given** two `Task` handles pinned to revision `R`
- **When** handle A commits a mutation advancing revision to `R + 1` and handle B subsequently calls `plan.execute()` built from revision `R`
- **Then** handle B fails fast with `RevisionConflictError` during reservation before issuing any model calls.

### Requirement: Schema v2 storage wire stability
Persisted tasks in `sprint-engine` `0.2.0` SHALL use `SCHEMA_VERSION = 2` with clean `sprint.engine` wire IDs and pure-JSON allowlisted serialization (rejecting v1 payloads). Additive optional root sections (`sealed_searches`) and defaulted fields (`PartialRunState.search_ref = None`) MUST remain backwards-compatible, and the harness wire guard MUST reject unintended removals or renames (`tests/unit/test_storage_codec.py`, `harness:wire-types-v1`, `INV-003`, `INV-015`).

#### Scenario: Persisting and reloading Schema v2 task artifacts
- **Given** a task created under `sprint-engine` `0.2.0` (`SCHEMA_VERSION = 2`)
- **When** a new Python subprocess opens the task via `SprintEngine(storage=storage).tasks.get(task_id)`
- **Then** all `ClassificationSpec`, `Program`, dataset, and run artifacts decode cleanly with zero legacy `classification_engine` wire IDs and pass the harness wire guard.

#### Scenario: Reloading both legacy inline and ref-backed PartialRunState payloads
- **Given** a Schema v2 task containing both legacy inline `PartialRunState` payloads (omitting `search_ref`) and ref-backed `sealed_searches` payloads
- **When** a new Python subprocess opens the task via `SprintEngine(storage=storage).tasks.get(task_id)`
- **Then** both payload shapes decode cleanly and pass `harness:wire-types-v1`.

### Requirement: Persisted identities are append-only
The engine MUST reject known asset collisions (including `sealed_searches`) before reservation and recheck at sealing. It SHALL never overwrite existing Spec, Program, sealed search, model, or evidence bindings; changed data requires a new dataset version (`tests/workflows/test_persisted.py`, `tests/workflows/test_baseline_reuse.py`, `INV-004`, `INV-009`, `INV-010`).

#### Scenario: Colliding candidate or version
- **Given** existing `prog:future:1` or `spec:future:1` bindings and a run named `future`
- **When** a candidate targets that ID, an evidence key is already bound, or a relabel requests the current version
- **Then** the conflict is rejected at the earliest knowable point, and reopening the historical revision still resolves the original bytes and bindings.

#### Scenario: Colliding sealed_searches binding
- **Given** an existing `sealed_searches["future"]` binding and an optimization run named `future`
- **When** the run attempts to reserve `future`
- **Then** the conflict is rejected before reservation with zero writes or model calls, and the historical sealed search binding remains unchanged.
