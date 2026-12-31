# Spec Delta: task-management

## MODIFIED Requirements

### Requirement: Task registration and versioned read views
`SprintEngine` SHALL expose `engine.models` and `engine.tasks`. `engine.tasks.create(task, ...)` SHALL persist only `TaskDefinition`, dataset, and initial `ClassificationSpec` without any model or `Program`, generating and returning `task_id` and `seed_spec_id` on a lazy, revision-pinned `Task` handle. `engine.tasks.list()` SHALL list tenant-visible tasks on `ListableTaskStorage` (`tests/unit/test_storage_queries.py`, `tests/workflows/test_managed.py`, INV-002, INV-010, INV-011).

#### Scenario: Creating a task without selecting a model
- **Given** a `SprintEngine` backed by `TaskStorage` and a valid `ClassificationTask`
- **When** a caller invokes `task = engine.tasks.create(classification_task)` without passing `task_id`, `model_profile`, `spec_id`, or `program_id`
- **Then** the engine validates the dataset and rules, generates unique nonblank `task.task_id` and `task.definition.seed_spec_id`, persists `definition`, `datasets`, and `specs[seed_spec_id]` while leaving `models` and `programs` empty, and returns a revision-pinned `Task` handle.

#### Scenario: Read-only inspection without model adapters
- **Given** tasks persisted in a `ListableTaskStorage` adapter
- **When** a caller initializes `SprintEngine(storage=storage)` with no `gateway`, calls `engine.tasks.list()`, and opens `task = engine.tasks.get(task_id)`
- **Then** tenant-visible task summaries are returned and `task` pins a single revision with lazy paginated access across `datasets`, `specs`, `programs`, `runs`, `results`, `samples`, and `diagnostics`.

#### Scenario: Multi-tenant isolation through injected storage
- **Given** a host-wrapped `TaskStorage` scoped to tenant A
- **When** `SprintEngine` lists or loads tasks
- **Then** only tenant A tasks are visible and accessing tenant B task IDs fails with not-found or access-denied errors without tenant logic inside the engine.

### Requirement: Three-layer ClassificationSpec, ModelProfile, and Program asset catalog
The engine SHALL store `ClassificationSpec`, `ModelProfile`, and `Program` separately. `task.programs.create(spec_id, model_profile_id, ...)` SHALL accept a profile ID or `ModelProfile`, generate and return a unique `program_id`, and bind them without duplicating rules or mutating dataset versions (`tests/unit/test_program_assets.py`, `tests/workflows/test_managed.py`, INV-010, INV-015).

#### Scenario: Combining a ClassificationSpec with two ModelProfiles
- **Given** a task created via `engine.tasks.create(classification_task)` with `seed_spec_id = task.definition.seed_spec_id` and two registered `ModelProfile` versions
- **When** a caller binds `seed_spec_id` via `task.programs.create(seed_spec_id, profile_a_id)` and refreshes to call `task.programs.create(seed_spec_id, profile_b)`
- **Then** two distinct engine-generated immutable `Program` IDs are stored referencing `seed_spec_id` without duplicating rule assets or mutating the dataset version, and `task.datasets.validate()` and `task.specs.get(seed_spec_id)` work before and after binding.
