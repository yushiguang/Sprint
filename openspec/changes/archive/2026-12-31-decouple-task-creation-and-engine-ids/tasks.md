# Tasks

## 1. ADR and TaskDefinition Schema Update (`engine`)

- [x] 1.1 Author `architecture/adr/0005-decouple-task-creation-and-engine-ids.md` documenting removal of `model_profile`/`task_id`/`spec_id`/`program_id` from `engine.tasks.create`, replacement of `TaskDefinition.seed_program_id` with `seed_spec_id`, engine-generated IDs on `TaskPrograms.create`, and required `program_id` on `task.optimize`; verify the ADR cites impacted `INV-*` and breaking API scope.
- [x] 1.2 Update `TaskDefinition` in `packages/engine/src/sprint/engine/_managed.py` to replace `seed_program_id` with `seed_spec_id: str` (validated nonblank in `__post_init__`), and update `_create_task_record` to generate `task_id = f"task-{uuid.uuid4().hex}"` and `spec_id = f"spec-{uuid.uuid4().hex}"`, persisting only `definition`, `datasets[dataset_version]`, and `specs[spec_id]` (no `models` or `programs` written); verify with unit tests in `tests/unit/test_storage_codec.py` and `tests/workflows/test_managed.py`.

## 2. Engine Entrypoints, Program Binding, and Optimization (`storage`, `engine`)

- [x] 2.1 Update `TaskRegistry.create` in `packages/engine/src/sprint/engine/_engine.py` to `create(self, task: ClassificationTask, *, definition: SpecDefinition | None = None, commit_id: str | None = None) -> Task`, and update `TaskPrograms.create` (`packages/engine/src/sprint/engine/tasks.py`) and `_create_program_binding` (`_engine.py`) to remove caller-supplied `program_id`, generate `prog-{uuid.uuid4().hex}`, and accept `model_profile_id: str | ModelProfile`; verify end-to-end `tasks.create` -> `datasets.validate` -> `specs.get(seed_spec_id)` -> `programs.create` flow via unit tests.
- [x] 2.2 Require explicit nonblank `program_id: str` in `Task.optimize` (`tasks.py`), `SprintEngine._plan_optimize` (`_engine.py`), and `workflows/optimization.py::optimize` (removing all `task_def.seed_program_id` lookups and ensuring blank/missing `program_id` produces `OptimizationPlan(ok=False)` in preflight and `ValueError` in direct workflow calls); verify with tests in `tests/workflows/test_plan_preparation.py` and `tests/workflows/test_baseline_reuse.py`.

## 3. Migrate Test Suites, Examples, and Registry Views

- [x] 3.1 Migrate existing workflow, unit, and example callers from `engine.tasks.create(id, task, model_profile=...)` / `task.optimize()` to the decoupled `task = engine.tasks.create(task)` -> `prog = task.programs.create(task.definition.seed_spec_id, ...)` -> `task.refresh().optimize(prog.program_id, ...)` flow, adding dedicated tests for model-free task creation, engine-generated unique IDs, and `INV-001`/`INV-002`/`INV-004`/`INV-010`/`INV-012` coverage; verify `uv run --directory packages/engine pytest` passes completely.
- [x] 3.2 Update `architecture/registry/invariants.yaml` (if any migrated test nodeids changed) and regenerate `architecture/generated/*` via `uv run --directory packages/engine python ../../tools/harness/cli.py generate`.

## 4. Final Verification

- [x] 4.1 Run full engine and harness checks (`ruff check src tests examples`, `mypy src`, `pytest`, `lint-imports`, `python tests/packaging/verify.py`, `python ../../tools/harness/cli.py check`, and `pytest ../../tools/harness/tests -v`) and verify all exit 0 with zero drift.

## Workflow follow-up

- Run independent audit (`sprint-auditor`) on the PR 2 diff and resolve any findings.
- Run `sprint-view-sync` and archive `openspec/changes/decouple-task-creation-and-engine-ids` before opening/merging PR 2.
