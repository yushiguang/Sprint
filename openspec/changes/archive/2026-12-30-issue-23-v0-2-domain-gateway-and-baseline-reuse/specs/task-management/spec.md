# Task Management Spec Delta

## MODIFIED Requirements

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

## REMOVED Requirements

### Requirement: v1 storage wire compatibility
**Reason**: Early-stage v0.1 → v0.2 architecture cleanup governed by ADR-0002 removes legacy `classification_engine` v1 wire aliases in favor of clean Schema v2 identifiers.
**Migration**: Upgrade tasks cleanly to `sprint-engine` `0.2.0` (`SCHEMA_VERSION = 2`); v1 task databases are intentionally unsupported in `0.2.0`.

## ADDED Requirements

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
Execution methods (`evaluate`, `optimize`, `replay`, `compare`, `diagnose`) on `Task` SHALL default to read-only zero-LM preflight returning a revision-pinned `Plan`. Execution SHALL occur exclusively via synchronous `plan.execute(control=...)` (no built-in async submit API in v0.2), rejecting invalid plans before touching storage or models (`tests/workflows/test_managed.py::test_two_stage_plan_execute_sync_and_invalid_plan_rejection`, `INV-004`, `INV-012`).

#### Scenario: Inspecting a plan before synchronous execution
- **Given** a valid `Task` handle at revision `R`
- **When** a caller invokes `plan = task.evaluate(program_id, split="validation")`
- **Then** zero model calls and zero storage commits occur, `plan.ok` is `True` with `plan.revision == R`, and calling `run = plan.execute()` runs synchronously and commits the result.
