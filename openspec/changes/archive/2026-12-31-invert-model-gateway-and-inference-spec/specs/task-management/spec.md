# Spec Delta: task-management

## REMOVED Requirements

### Requirement: Three-layer ClassificationSpec, ModelProfile, and Program asset catalog
**Reason**: `ModelProfile` and the task/global `models` catalog are replaced by host-owned `model_id` references plus engine-owned `InferenceSpec` value objects embedded directly inside `Program`.
**Migration**: Bind programs using `task.programs.create(spec_id, model_id, inference=InferenceSpec(...))` without registering a `ModelProfile`.

## ADDED Requirements

### Requirement: Orthogonal ClassificationSpec and Program with embedded InferenceSpec
The engine SHALL store immutable `ClassificationSpec` rule assets separately from `Program` bindings (`program_id`, `spec_id`, `spec_digest`, `model_id`, `inference: InferenceSpec`). `task.programs.create(spec_id, model_id, *, inference=InferenceSpec(), ...)` SHALL generate and return a unique `program_id` without duplicating rules or mutating dataset versions (`tests/unit/test_program_assets.py`, `tests/workflows/test_managed.py`, INV-010, INV-015).

#### Scenario: Binding one ClassificationSpec to two model configurations
- **Given** a persisted `ClassificationSpec` (`seed_spec_id`) and two host model configurations (`model_id="m1"` with `InferenceSpec(temperature=0.0)` and `model_id="m2"` with `InferenceSpec(temperature=0.2)`)
- **When** a caller creates two `Program` bindings via `task.programs.create(...)`
- **Then** two distinct engine-generated immutable `Program` IDs are stored with their embedded `InferenceSpec` without duplicating rule assets or mutating the dataset version.

## MODIFIED Requirements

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
