## Why

Currently `engine.tasks.create(...)` requires the caller to supply `task_id`, `model_profile`, `spec_id`, and `program_id` up front, coupling task creation (uploading dataset and initial classification rules) with model selection and forcing host applications to invent engine-internal primary keys. Under the principle "whoever owns an object's lifecycle creates its primary key", Sprint should decouple task creation from model binding and generate primary keys for engine-managed entities (`Task`, `ClassificationSpec`, `Program`, `Run`) itself (Phase 2 of 3, after `remove-persisted-replay`).

## What Changes

- **BREAKING**: Change `engine.tasks.create` to `create(task: ClassificationTask, *, definition: SpecDefinition | None = None, commit_id: str | None = None) -> Task`:
  - Remove `task_id`, `model_profile`, `spec_id`, and `program_id` parameters.
  - Engine generates and returns `task_id` (`task-<uuid4>`) and `seed_spec_id` (`spec-<uuid4>`).
  - Persist only `definition`, `datasets[dataset_version]`, and `specs[seed_spec_id]`; leave `models` and `programs` empty until explicit program binding.
- **BREAKING**: Replace `TaskDefinition.seed_program_id` with `TaskDefinition.seed_spec_id: str` (nonblank).
- **BREAKING**: Change `task.programs.create(spec_id, model_profile_id, *, expected_revision=None, commit_id=None) -> Program`:
  - Remove caller-supplied `program_id`; engine generates and returns `program_id` (`prog-<uuid4>`).
  - Accept `model_profile_id: str | ModelProfile` cleanly in `_create_program_binding` (delegating to `_resolve_profile_in_repo`).
- **BREAKING**: Require explicit nonblank `program_id: str` in `task.optimize(program_id, ...)`, `SprintEngine._plan_optimize`, and `workflows/optimization.py::optimize` (symmetric with `task.evaluate(program_id, ...)`, eliminating nullable `seed_program_id` fallback branches).
- Keep `ExecutionControl(run_id=...)` defaulting to engine-generated `run-<uuid4>` while allowing callers to pass back an engine-issued `run_id` for idempotent retry reconciliation (`INV-012`), and keep optional `commit_id` for idempotent mutation retries (`INV-004`).

## Capabilities

### Modified Capabilities

- `task-management`: Decouple task creation from model/program binding and make the engine generate and return `task_id`, `spec_id`, and `program_id`.
- `optimization`: Require explicit `program_id` on `task.optimize(program_id, ...)` instead of falling back to a task-level `seed_program_id`.

## Impact

- **Affected modules**: `storage` (`tasks.py`), `engine` (`_engine.py`, `_managed.py`, `workflows/optimization.py`), plus `architecture/` ADR/registry/generated views and workflow/unit tests.
- **Impacted invariants**: `INV-001`, `INV-002` (dataset validation at task creation unchanged without model), `INV-004` (CAS & `commit_id` idempotency), `INV-010` (reopening tasks by engine-returned `task_id`), `INV-011` (breaking public signature updates on `TaskRegistry.create`, `TaskPrograms.create`, `Task.optimize`), `INV-012` (run idempotency).
- **Compatibility**: Early-development **BREAKING** public API and `TaskDefinition` schema change (no production legacy DBs); document in `architecture/adr/0005-decouple-task-creation-and-engine-ids.md` and regenerate `architecture/generated/*`.

## Non-goals

- Do NOT invert `ModelGateway` or replace `ModelProfile` with `InferenceSpec` yet (isolated in PR 3: `invert-model-gateway-and-inference-spec`).
- Do NOT change `TaskStorage` protocol primitives (storage adapters remain keyed by `task_id`).
- Do NOT alter dataset validation (`INV-002`) or GEPA search/budget semantics (`INV-001`, `INV-013`).
