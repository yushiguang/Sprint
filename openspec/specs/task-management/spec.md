# Task Management Specification

## Purpose

Defines task registration, versioned snapshot inspection, optimistic concurrency control, and failure-safe commit resolution for `OptimizationEngine` and `TaskStorage`.

## Requirements

### Requirement: Task registration and versioned read views
The engine SHALL register a `ClassificationTask` under a caller-supplied `task_id` via `OptimizationEngine(storage=storage).create_task(task_id, task)` and expose immutable revision-pinned read views via `load_task(task_id)` without requiring model injection.

#### Scenario: Read-only inspection without model adapters
- **Given** a task has been persisted in `TaskStorage`
- **When** a caller initializes `OptimizationEngine(storage=storage)` with no `task_lm` or `reflection_lm` and calls `load_task(task_id)`
- **Then** the returned `TaskView` pins a single revision and provides paginated access to `datasets`, `programs`, `runs`, `results`, `samples`, and `diagnostics` via `next_cursor`.

### Requirement: Optimistic revision concurrency and safe commit recovery
Mutations SHALL validate `expected_revision` against the current task revision. Logical retries MUST reuse the original `run_id` with a new `ExecutionControl`. When persistence raises `CommitUnconfirmed`, callers MUST reconcile using `resolve_commit` instead of retrying with a new `run_id`.

#### Scenario: Unconfirmed commit reconciliation
- **Given** a mutating run encounters `CommitUnconfirmed`
- **When** the caller invokes `resolve_commit` with the original `run_id`
- **Then** the engine reconciles committed vs uncommitted state without duplicating the run or losing confirmed `partial` results readable from `view.runs.get(run_id).partial`.

### Requirement: v1 storage wire compatibility
Persisted v1 task artifacts and wire type IDs MUST remain readable across engine upgrades without requiring data rewrites.

#### Scenario: Reloading existing v1 task data
- **Given** a task persisted under v1 wire type IDs
- **When** a newer engine build loads the task via `OptimizationEngine(storage=storage).load_task(task_id)`
- **Then** all persisted records load cleanly and the harness wire-ID guard confirms no existing v1 wire type ID was removed or renamed.
