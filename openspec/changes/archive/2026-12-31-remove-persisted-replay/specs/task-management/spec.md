# Spec Delta: task-management

## MODIFIED Requirements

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

### Requirement: Request identity pins the execution decision
For a logical `run_id` in `evaluate`, `search`, or `run`, the engine SHALL compare original revision, frozen inputs, configuration, role IDs/digests, and reuse binding. Identical committed requests MUST return original results without rerunning; conflicts MUST fail before inference (`tests/workflows/test_managed.py`, `tests/workflows/test_baseline_reuse.py`, INV-004, INV-012).

#### Scenario: Concurrent redelivery and identity conflict
- **Given** two executions with distinct controls for the same logical ID and frozen request
- **When** both race at reservation, then the successful request is delivered again after another revision
- **Then** only one worker incurs the model work; a successful retry reads the original result, while a different original revision, equal-behavior different profile ID, changed configuration or different reuse binding conflicts.

### Requirement: Persistence and API migration gates stay closed by default
The codec and wire generator MUST share one admission table rejecting runtime types (ADR-0003) and removed `ReplayPlan` (ADR-0004). Schema v2 SHALL reject v1, and the API gate MUST allow only ADR-approved migrations (`tests/unit/test_storage_codec.py`, `harness:wire-types-v1`, `griffe:api-snapshot`, INV-003, INV-011, INV-015).

#### Scenario: Runtime values cannot cross the codec
- **Given** each excluded runtime type, a crafted `ReplayPlan` wire envelope, a nested container and `extra_types`
- **When** attempting direct or nested round trips, legacy reads or registration to bypass admission
- **Then** runtime objects, `ReplayPlan` and v1 payloads fail closed, while legitimate v2 domain types round-trip; an unrelated wire removal fails the guard.

#### Scenario: No generic breakage waiver
- **Given** approved migrations recorded in ADRs
- **When** checking API compatibility, then adding an unapproved break, substituting an unrelated symbol, or simulating tool failure
- **Then** only approved ADR migrations succeed; any unapproved break fails the gate.
