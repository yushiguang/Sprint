# Spec Delta: optimization

## MODIFIED Requirements

### Requirement: Optimization modes and test-split isolation
`task.optimize(program_id, ..., mode="search" | "run")` SHALL require an explicit nonblank `program_id` and return an `OptimizationPlan` executed synchronously via `.execute(control=...)`. The held-out `test` split MUST stay isolated from search, reflection, and baseline reuse (`tests/workflows/test_acceptance.py`, `tests/workflows/test_plan_preparation.py`, INV-001).

#### Scenario: Running optimization with held-out test split
- **Given** a `Task` with train, validation, and test splits, a `Program` created via `task.programs.create(task.definition.seed_spec_id, profile_id)`, and a configured `ModelGateway`
- **When** a caller invokes `plan = task.optimize(program.program_id, mode="run")` and calls `plan.execute()`
- **Then** `plan` validates test-split presence before reservation, search uses only non-test data, and `test` is evaluated strictly in the post-search stage.

#### Scenario: Rejecting missing or blank program_id before reservation
- **Given** a `Task` created without any bound `Program`
- **When** a caller calls `task.optimize("")` or invokes internal `workflows/optimization.py::optimize` with a blank or unknown `program_id`
- **Then** `task.optimize` returns an invalid `OptimizationPlan(ok=False)` with an explicit error and zero storage writes or model calls, and direct execution raises `ValueError` / `ObjectNotFoundError` before reservation.
