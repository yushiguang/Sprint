# Task Management Specification

## Purpose

Defines task registration, versioned snapshot inspection, optimistic concurrency control, and failure-safe commit resolution for `SprintEngine` and `TaskStorage`.

## Requirements

### Requirement: Task registration and versioned read views
`SprintEngine` SHALL expose `engine.tasks` (removing `engine.models`), where `engine.tasks.create(task, ...)` persists `TaskDefinition`, dataset, and initial `ClassificationSpec` without any model or `Program`, generates `task_id` and `seed_spec_id`, and returns a lazy revision-pinned `Task` handle readable without a gateway. `engine.tasks.list()` SHALL list tenant-visible tasks (`tests/unit/test_storage_queries.py`, INV-002, INV-010, INV-011).

#### Scenario: Creating a task without selecting a model
- **Given** a `SprintEngine` backed by `TaskStorage` and a valid `ClassificationTask`
- **When** a caller invokes `task = engine.tasks.create(classification_task)`
- **Then** the engine validates the dataset and rules, generates unique nonblank `task.task_id` and `task.definition.seed_spec_id`, persists `definition`, `datasets`, and `specs[seed_spec_id]` while leaving `programs` empty, and returns a revision-pinned `Task` handle.

#### Scenario: Read-only inspection without model adapters
- **Given** tasks persisted in a `ListableTaskStorage` adapter
- **When** a caller initializes `SprintEngine(storage=storage)` with `gateway=None`, calls `engine.tasks.list()`, and opens `task = engine.tasks.get(task_id)`
- **Then** tenant-visible task summaries are returned and `task` pins a single revision with lazy paginated access across `datasets`, `specs`, `programs`, `runs`, `results`, `samples`, and `diagnostics`.

#### Scenario: Multi-tenant isolation through injected storage
- **Given** a host-wrapped `TaskStorage` scoped to tenant A
- **When** `SprintEngine` lists or loads tasks
- **Then** only tenant A tasks are visible and accessing tenant B task IDs fails with not-found or access-denied errors without tenant logic inside the engine.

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

### Requirement: Mandatory two-stage synchronous Plan and execute workflow
Evaluation, optimization, comparison, diagnosis, review and sample addition SHALL prepare a read-only, zero-LM, revision-pinned Plan. Only synchronous `plan.execute(control=...)` MAY perform work; invalid requests MUST yield `ok=False` before writes or inference. Persisted `task.replay` and `ReplayPlan` MUST NOT exist (`tests/workflows/test_managed.py`, `tests/workflows/test_plan_preparation.py`, INV-001, INV-004, INV-011, INV-012).

#### Scenario: Inspecting a plan before synchronous execution
- **Given** a valid task at revision `R`
- **When** a caller requests `task.evaluate(program_id, split="validation")`
- **Then** the plan is valid at `R`, writes and model calls remain zero, and executing it synchronously commits the result against `R`.

#### Scenario: Reject independently knowable errors
- **Given** a task with two train rows and validation IDs `v1,v2`
- **When** planning with a blank explicit ID, reflection batch of three, missing test in run mode, cross-split comparison, duplicate sample, invalid review membership or blank/conflicting commit ID
- **Then** each case independently returns an invalid Plan; even attempted execution leaves put, reserve, commit and HTTP counts at zero.

#### Scenario: Freeze nested inputs before any reservation
- **Given** a valid Plan using mutable examples, label versions, policy or optimizer configuration
- **When** the caller mutates a nested value after planning or at a reservation barrier
- **Then** scoring, stored content and request identity reflect the validated deep snapshot only, including the input keys of each example.

#### Scenario: Persisted replay entrypoints are absent
- **Given** the `sprint.engine` public facade and a loaded `Task` handle
- **When** inspecting exported symbols and `Task` attributes
- **Then** neither `ReplayPlan` nor `Task.replay` is exposed, while `DatasetEvaluator.evaluate_predictions` remains available for non-persisted scoring.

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
The engine MUST reject known asset collisions (including `sealed_searches`) before reservation and recheck at sealing. It SHALL never overwrite existing Spec, Program, sealed search, model, or evidence bindings; changed data requires a new dataset version (`tests/workflows/test_persisted.py`, `tests/workflows/test_baseline_reuse.py`, `INV-004`, `INV-009`, `INV-010`).

#### Scenario: Colliding candidate or version
- **Given** existing `prog:future:1` or `spec:future:1` bindings and a run named `future`
- **When** a candidate targets that ID, an evidence key is already bound, or a relabel requests the current version
- **Then** the conflict is rejected at the earliest knowable point, and reopening the historical revision still resolves the original bytes and bindings.

#### Scenario: Colliding sealed_searches binding
- **Given** an existing `sealed_searches["future"]` binding and an optimization run named `future`
- **When** the run attempts to reserve `future`
- **Then** the conflict is rejected before reservation with zero writes or model calls, and the historical sealed search binding remains unchanged.

### Requirement: Request identity pins the execution decision
For a logical `run_id` in `evaluate`, `search`, or `run`, the engine SHALL compare original revision, frozen inputs, configuration, role IDs/digests, and reuse binding. Identical committed requests MUST return original results without rerunning; conflicts MUST fail before inference (`tests/workflows/test_managed.py`, `tests/workflows/test_baseline_reuse.py`, INV-004, INV-012).

#### Scenario: Concurrent redelivery and identity conflict
- **Given** two executions with distinct controls for the same logical ID and frozen request
- **When** both race at reservation, then the successful request is delivered again after another revision
- **Then** only one worker incurs the model work; a successful retry reads the original result, while a different original revision, equal-behavior different profile ID, changed configuration or different reuse binding conflicts.

### Requirement: Persistence and API migration gates stay closed by default
The codec and wire generator MUST share one admission table admitting `InferenceSpec` and `TokenUsage` while rejecting runtime gateway types and removed `ModelProfile` (ADR-0006). Schema v2 SHALL reject v1, and the API gate MUST allow only ADR-approved migrations (`tests/unit/test_storage_codec.py`, `harness:wire-types-v1`, `griffe:api-snapshot`, INV-003, INV-011, INV-015).

#### Scenario: Runtime values cannot cross the codec
- **Given** `ModelCapabilities`, `ModelRequest`, `ModelResponse`, a crafted `ModelProfile` wire envelope, a nested container and `extra_types`
- **When** attempting direct or nested round trips, legacy reads or registration to bypass admission
- **Then** runtime gateway objects, `ModelProfile` and v1 payloads fail closed, while `InferenceSpec`, `Program`, `TokenUsage`, and aggregated statistics round-trip cleanly.

#### Scenario: No generic breakage waiver
- **Given** approved migrations recorded in ADRs
- **When** checking API compatibility, then adding an unapproved break, substituting an unrelated symbol, or simulating tool failure
- **Then** only approved ADR migrations succeed; any unapproved break fails the gate.

### Requirement: Orthogonal ClassificationSpec and Program with embedded InferenceSpec
The engine SHALL store immutable `ClassificationSpec` rule assets separately from `Program` bindings (`program_id`, `spec_id`, `spec_digest`, `model_id`, `inference: InferenceSpec`). `task.programs.create(spec_id, model_id, *, inference=InferenceSpec(), ...)` SHALL generate and return a unique `program_id` without duplicating rules or mutating dataset versions (`tests/unit/test_program_assets.py`, `tests/workflows/test_managed.py`, INV-010, INV-015).

#### Scenario: Binding one ClassificationSpec to two model configurations
- **Given** a persisted `ClassificationSpec` (`seed_spec_id`) and two host model configurations (`model_id="m1"` with `InferenceSpec(temperature=0.0)` and `model_id="m2"` with `InferenceSpec(temperature=0.2)`)
- **When** a caller creates two `Program` bindings via `task.programs.create(...)`
- **Then** two distinct engine-generated immutable `Program` IDs are stored with their embedded `InferenceSpec` without duplicating rule assets or mutating the dataset version.
