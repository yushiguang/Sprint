# Task Management Specification

## Purpose

Defines task registration, versioned snapshot inspection, optimistic concurrency control, and failure-safe commit resolution for `SprintEngine` and `TaskStorage`.

## Requirements

### Requirement: Task registration and versioned read views
`SprintEngine` SHALL expose `engine.models` and `engine.tasks`, where `create` and `get` return a lazy, revision-pinned `Task` handle (supporting `refresh()` and cursor pagination) without requiring gateway credentials for reads. When storage implements optional `ListableTaskStorage`, `engine.tasks.list()` SHALL list tenant-visible tasks (`tests/unit/test_storage_queries.py::test_task_handle_lazy_reads_and_list_tasks`, `INV-010`, `INV-011`).

#### Scenario: Read-only inspection without model adapters
- **Given** tasks persisted in a `ListableTaskStorage` adapter
- **When** a caller initializes `SprintEngine(storage=storage)` with no `gateway`, calls `engine.tasks.list()`, and opens `task = engine.tasks.get(task_id)`
- **Then** tenant-visible task summaries are returned and `task` pins a single revision with lazy paginated access across `datasets`, `specs`, `programs`, `runs`, `results`, `samples`, and `diagnostics`.

#### Scenario: Multi-tenant isolation through injected storage
- **Given** a host-wrapped `TaskStorage` scoped to tenant A
- **When** `SprintEngine` lists or loads tasks
- **Then** only tenant A tasks are visible and accessing tenant B task IDs fails with not-found or access-denied errors without tenant logic inside the engine.

### Requirement: Optimistic revision concurrency and safe commit recovery
Task mutations SHALL validate `expected_revision` via storage atomic CAS and persisted `active` exclusivity without external distributed locks. Retries MUST reuse `run_id` with a new `ExecutionControl`, and `CommitUnconfirmed` MUST be reconciled via `resolve_commit` (`tests/workflows/test_managed.py::test_commit_unconfirmed_on_finish_propagates_and_recovers_without_rerun`, `INV-004`, `INV-012`).

#### Scenario: Unconfirmed commit reconciliation
- **Given** a mutating run encounters `CommitUnconfirmed`
- **When** the caller invokes `resolve_commit` with the original `run_id`
- **Then** the engine reconciles committed vs uncommitted state without duplicating the run or losing confirmed `partial` results readable from `task.runs.get(run_id).partial`.

#### Scenario: Concurrent mutation rejected between plan and execute
- **Given** two `Task` handles pinned to revision `R`
- **When** handle A commits a mutation advancing revision to `R + 1` and handle B subsequently calls `plan.execute()` built from revision `R`
- **Then** handle B fails fast with `RevisionConflictError` during reservation before issuing any model calls.

### Requirement: Schema v2 storage wire stability
Persisted tasks in `sprint-engine` `0.2.0` SHALL use `SCHEMA_VERSION = 2` with clean `sprint.engine` wire IDs and pure-JSON allowlisted serialization (rejecting v1 payloads). The harness wire guard MUST reject unintended removal or renaming of Schema v2 wire IDs (`tests/unit/test_storage_codec.py::test_schema_v2_wire_roundtrip_and_rejects_v1`, `harness:wire-types`, `INV-003`, `INV-015`).

#### Scenario: Persisting and reloading Schema v2 task artifacts
- **Given** a task created under `sprint-engine` `0.2.0` (`SCHEMA_VERSION = 2`)
- **When** a new Python subprocess opens the task via `SprintEngine(storage=storage).tasks.get(task_id)`
- **Then** all `ClassificationSpec`, `ModelProfile`, `Program`, dataset, and run artifacts decode cleanly with zero legacy `classification_engine` wire IDs and pass the harness wire guard.

### Requirement: Three-layer ClassificationSpec, ModelProfile, and Program asset catalog
The engine SHALL store `ClassificationSpec` (rules, contract, `instructions`/`demos` inherited by child candidates), `ModelProfile` (declarative model behavior), and `Program` (`spec_id` + `model_profile_id`) separately. `Dataset` versions SHALL increment only on sample/review mutations; evaluation and diagnostic outputs MUST remain external (`tests/unit/test_program_assets.py::test_three_layer_spec_profile_program_roundtrip_and_inheritance`, `INV-010`, `INV-015`).

#### Scenario: Combining a ClassificationSpec with two ModelProfiles
- **Given** a persisted `ClassificationSpec` and two registered `ModelProfile` versions
- **When** a caller creates two `Program` bindings referencing the same `spec_id` with different `model_profile_id` values
- **Then** two distinct immutable `Program` IDs are stored without duplicating rule assets or mutating the dataset version.

### Requirement: Mandatory two-stage synchronous Plan and execute workflow
Evaluation, optimization, replay, comparison, diagnosis, review and sample addition SHALL share read-only, zero-LM preparation of a revision-pinned Plan. Only synchronous `plan.execute(control=...)` MAY perform work. Invalid requests MUST yield `ok=False` and errors; execution MUST reject them before writes, reservation or inference (`tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py`, INV-001, INV-002, INV-004, INV-012).

#### Scenario: Inspecting a plan before synchronous execution
- **Given** a valid task at revision `R`
- **When** a caller requests `task.evaluate(program_id, split="validation")`
- **Then** the plan is valid at `R`, writes and model calls remain zero, and executing it synchronously commits the result against `R`.

#### Scenario: Reject independently knowable errors
- **Given** a task with two train rows and validation IDs `v1,v2`
- **When** planning with a blank explicit ID, missing or repeated replay ID, reflection batch of three, missing test in run mode, cross-split comparison, duplicate sample, invalid review membership or blank/conflicting commit ID
- **Then** each case independently returns an invalid Plan; even attempted execution leaves put, reserve, commit and HTTP counts at zero.

#### Scenario: Freeze nested inputs before any reservation
- **Given** a valid Plan using mutable prediction signals, examples, label versions, policy or optimizer configuration
- **When** the caller mutates a nested value after planning or at a reservation barrier
- **Then** scoring, stored content and request identity reflect the validated deep snapshot only, including the input keys of each example.

### Requirement: Offline publication obeys the caller's control
`compare`, `diagnose`, `apply_reviews` and `add_samples` SHALL bind the supplied `ExecutionControl` once, check cancellation at entry and during staging, adjudicate via `prepare_success` before root CAS, and close the control on every terminal path. They MUST preserve `CommitUnconfirmed` and original commit identity (`tests/unit/test_runtime.py`, `tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py`, INV-004, INV-005).

#### Scenario: Cancellation before and during staging
- **Given** each of the four valid Plans and a fresh real control
- **When** cancellation is accepted before execution or while the first staged object is blocked
- **Then** the former writes nothing; neither case advances the root revision or publishes a result, and the control cannot be rebound.

#### Scenario: Cancellation loses to commit preparation
- **Given** a barrier in root CAS after successful preparation
- **When** a second thread requests cancellation and then releases the barrier
- **Then** cancellation returns false; the confirmed result is published once, or a lost confirmation remains reconcilable under the same identity.

### Requirement: Persisted identities are append-only
The engine MUST reject known asset collisions before reservation and recheck at sealing. It SHALL never overwrite existing Spec, Program, model or evidence bindings; changed data requires a new dataset version (`tests/workflows/test_persisted.py`, `tests/unit/test_program_assets.py`, `tests/unit/test_storage_queries.py`, INV-004, INV-009, INV-010).

#### Scenario: Colliding candidate or version
- **Given** existing `prog:future:1` or `spec:future:1` bindings and a run named `future`
- **When** a candidate targets that ID, an evidence key is already bound, or a relabel requests the current version
- **Then** the conflict is rejected at the earliest knowable point, and reopening the historical revision still resolves the original bytes and bindings.

### Requirement: Request identity pins the execution decision
For a logical `run_id`, the engine SHALL compare the original revision, effective request inputs and configuration, role IDs and digests, and frozen reuse decision including source and record digest. The same committed request MUST return its original result without reselecting sources or rerunning. Conflicting requests MUST fail before inference (`tests/workflows/test_managed.py`, `tests/workflows/test_baseline_reuse.py`, INV-004, INV-012).

#### Scenario: Concurrent redelivery and identity conflict
- **Given** two executions with distinct controls for the same logical ID and frozen request
- **When** both race at reservation, then the successful request is delivered again after another revision
- **Then** only one worker incurs the model work; a successful retry reads the original result, while a different original revision, equal-behavior different profile ID, changed configuration or different reuse binding conflicts.

### Requirement: Persistence and API migration gates stay closed by default
The codec and wire generator MUST use one explicit admission table, rejecting runtime-only types in ADR-0003 on encoding, decoding and extension registration. Schema v2 SHALL reject v1 and preserve legitimate values. The API gate MUST compare the requested ref and recognize only the exact ADR-0002 migration recorded in ADR-0003 (`tests/unit/test_storage_codec.py`, `tools/harness/tests/test_harness.py`, `harness:wire-types-v1`, `griffe:api-snapshot`, INV-003, INV-011, INV-015).

#### Scenario: Runtime values cannot cross the codec
- **Given** each excluded type, a nested container, a crafted type envelope and `extra_types`
- **When** attempting direct or nested round trips, legacy reads or registration to bypass admission
- **Then** runtime objects and v1 fail closed, while v2 profile, safe runtime settings, attempts, usage and aggregated statistics round-trip; an unrelated wire removal fails the guard.

#### Scenario: No generic breakage waiver
- **Given** the exact 14 object and four parameter removals against version 0.1.0
- **When** checking 0.2.0, then adding a new break, substituting an unrelated symbol, comparing same versions with breakage or simulating tool failure
- **Then** only the approved migration succeeds; the other checks report failure.
