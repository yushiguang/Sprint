# ADR-0005: Decouple task creation from model binding and generate engine IDs

- **Status:** Accepted
- **Date:** 2026-12-31
- **Related:** `openspec/changes/decouple-task-creation-and-engine-ids`
- **Follows:** [ADR-0004](0004-remove-persisted-replay.md) (Phase 2 of 3-PR refactor).

## Context

Previously `engine.tasks.create(...)` required callers to supply `task_id`, `model_profile`, `spec_id`, and `program_id` up front. That coupled task creation (registering a dataset and initial classification rules) with model selection and forced host applications to invent engine-internal primary keys. Under the lifecycle-ownership principle — *whoever owns an object's lifecycle generates its primary key* — the engine should create and return IDs for `Task`, `ClassificationSpec`, `Program`, and `Run`, while keeping model binding as a separate explicit step.

## Decision

### 1. Decouple `engine.tasks.create(...)` and generate `task_id` / `seed_spec_id` (INV-002, INV-004, INV-010, INV-011)

- Change `TaskRegistry.create` (`packages/engine/src/sprint/engine/_engine.py`) and `ManagedTasks._create_task_record` (`packages/engine/src/sprint/engine/_managed.py`) to:
  ```python
  create(
      self,
      task: ClassificationTask,
      *,
      definition: SpecDefinition | None = None,
      commit_id: str | None = None,
  ) -> Task
  ```
- Remove `task_id`, `model_profile`, `spec_id`, and `program_id` parameters.
- Generate `task_id = f"task-{uuid.uuid4().hex}"` and `spec_id = f"spec-{uuid.uuid4().hex}"` inside `_create_task_record`.
- Persist only `definition`, `datasets[dataset_version]`, and `specs[spec_id]`. Leave `models` and `programs` empty until explicit program binding.
- Retain `SampleEvaluator`, `validate_program_options`, `export_spec`, and `validate_dataset` (`INV-002`) during model-free task creation.

### 2. Replace `TaskDefinition.seed_program_id` with `TaskDefinition.seed_spec_id` (INV-003)

- Update `TaskDefinition` in `packages/engine/src/sprint/engine/_managed.py` to replace `seed_program_id: str` with `seed_spec_id: str` (validated nonblank in `__post_init__`).
- The wire type ID `sprint.engine._managed.TaskDefinition` is unchanged, but removing the `seed_program_id` dataclass field is a breaking wire-baseline change caught by `tools/harness/wire_guard.py`.
- Regenerate `architecture/generated/wire-types-v1.json` once with `tools/harness/cli.py generate --allow-breaking-wire-change` after confirming this is the sole wire change; subsequent `harness check` runs MUST use no bypass flag.

### 3. Generate `program_id` on `TaskPrograms.create` and accept `str | ModelProfile` (INV-004, INV-010, INV-011)

- Change `TaskPrograms.create` (`packages/engine/src/sprint/engine/tasks.py`) and `_create_program_binding` (`packages/engine/src/sprint/engine/_engine.py`) to remove caller-supplied `program_id` and generate `pid = f"prog-{uuid.uuid4().hex}"`.
- Accept `model_profile_id: str | ModelProfile` by delegating directly to `_resolve_profile_in_repo(repo, model_profile_id)`.
- Preserve optional `commit_id` and CAS `expected_revision` handling (`INV-004`).

### 4. Require explicit nonblank `program_id: str` in optimization (INV-001, INV-011, INV-012)

- Require `program_id: str` (no default `None`, no `seed_program_id` fallback) in `Task.optimize` (`tasks.py`), `SprintEngine._plan_optimize` (`_engine.py`), and `workflows/optimization.py::optimize`.
- Validate `_require_nonblank("program_id", program_id)` inside `_plan_optimize`'s `try:` block so blank/invalid/unknown `program_id` returns `OptimizationPlan(ok=False, errors=(...), ...)` with zero storage writes or LM calls.
- Validate `_require_nonblank("program_id", program_id)` upfront in `workflows/optimization.py::optimize` before opening storage or reserving a run.
- Keep `ExecutionControl(run_id=...)` defaulting to engine-generated `run-<hex>` while still allowing callers to supply an engine-issued `run_id` for idempotent retry reconciliation (`INV-012`).

## Consequences

- **Breaking public API & `TaskDefinition` wire schema change:** Early-development breaking change with no production legacy DBs. Affected public signatures: `TaskRegistry.create`, `TaskPrograms.create`, `Task.optimize`, and `TaskDefinition.seed_spec_id`.
- **Clean lifecycle ownership:** Hosts no longer invent `task_id`, `spec_id`, or `program_id`, and task creation no longer requires a model gateway or model profile.
- **Retry trade-off on `tasks.create`:** Because hosts cannot pre-assign `task_id`, retrying `engine.tasks.create` after a lost confirmation requires persisting the returned `task_id` or cleaning up orphaned tasks.
- **Scope boundary:** `ModelGateway` inversion and `InferenceSpec` remain isolated in PR 3 (`invert-model-gateway-and-inference-spec`).
