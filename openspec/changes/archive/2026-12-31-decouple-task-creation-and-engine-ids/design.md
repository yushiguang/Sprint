# Design: decouple-task-creation-and-engine-ids

## Context

See `proposal.md` for motivation. This is Phase 2 of the 3-PR refactor and assumes PR 1 (`remove-persisted-replay`) has already removed persisted `task.replay` and its reliance on `task_def.seed_program_id`.

Currently:
- `TaskRegistry.create(task_id, task, *, model_profile, definition=None, spec_id="spec-seed", program_id="prog-seed", commit_id=None)` forces model selection at task creation and takes caller-supplied internal IDs.
- `TaskDefinition` stores `seed_program_id: str` and lacks `seed_spec_id`.
- `TaskPrograms.create(spec_id, model_profile_id, *, program_id=None, ...)` accepts caller-supplied `program_id` and rejects inline `ModelProfile` because `_create_program_binding` calls `_require_nonblank("model_profile_id", ...)` before `_resolve_profile_in_repo`.
- `Task.optimize(program_id=None, ...)` falls back to `task_def.seed_program_id`.

## Goals / Non-Goals

**Goals:**
- Strictly enforce lifecycle ownership of primary keys: engine generates and returns `task_id` (`task-<uuid4>`), `seed_spec_id` (`spec-<uuid4>`), and `program_id` (`prog-<uuid4>`).
- Completely decouple `engine.tasks.create(...)` from model selection and program creation.
- Make `task.optimize(program_id, ...)` symmetric with `task.evaluate(program_id, ...)` by requiring an explicit nonblank `program_id: str`.
- Support passing `str | ModelProfile` to `task.programs.create(spec_id, model_profile_id, ...)`.

**Non-Goals:**
- Inverting `ModelGateway` or replacing `ModelProfile` with `InferenceSpec` (PR 3).
- Changing search-generated candidate IDs (`spec:<run_id>:<cid>`, `prog:<run_id>:<cid>`) which are already engine-generated.
- Removing `commit_id` or `ExecutionControl(run_id=...)` idempotency mechanisms (`INV-004`, `INV-012`).

## Decisions

1. **Remove `model_profile` and `program_id` from `engine.tasks.create` instead of making `model_profile=None` optional**
   - Rationale: Eliminates dual-mode task creation, nullable `seed_program_id: str | None`, and defensive null-branching across planning and optimization workflows.
   - Alternative considered: Keep `model_profile: str | ModelProfile | None = None` and `seed_program_id: str | None = None`; rejected because early development allows clean breaking simplification with zero legacy DBs.

2. **Generate `task_id`, `seed_spec_id`, and `program_id` inside the engine via UUID4 prefixes**
   - Rationale: Aligns with "whoever owns lifecycle generates the primary key". Prefix formats (`task-<hex>`, `spec-<hex>`, `prog-<hex>`) match existing `run-<hex>` in `ExecutionControl` and avoid collisions with `MODEL_CATALOG_TASK_ID` (`__sprint_models__`) and search-derived IDs (`spec:<run_id>:<cid>`, `prog:<run_id>:<cid>`).
   - Alternative considered: Keep optional caller-supplied `task_id`/`program_id`; rejected by user decision to enforce strict lifecycle ownership of primary keys.

3. **Keep `TaskDefinition.seed_spec_id: str` and delete `TaskDefinition.seed_program_id`**
   - Rationale: Every task always has an initial `ClassificationSpec` created from `ClassificationTask.program`, so `seed_spec_id` is always a nonblank `str` with no nullable state.

4. **Preserve idempotency without caller-supplied primary keys**
   - Rationale: `task.programs.create(..., commit_id=...)` uses `commit_id` for CAS retry reconciliation (`INV-004`); `plan.execute(control=ExecutionControl())` generates `run-<hex>` by default and lets callers reuse an engine-generated `run_id` when retrying an uncertain execution (`INV-012`).

## Blast Radius

| Module ID | Allowed Dependencies | Affected Files | Primary Tests |
| --- | --- | --- | --- |
| `storage` | `[]` | `tasks.py` | `tests/unit/test_storage_queries.py`, `tests/unit/test_storage_codec.py` |
| `engine` | `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization` | `_engine.py`, `_managed.py`, `workflows/optimization.py` | `tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py`, `tests/workflows/test_plan_preparation.py`, `tests/workflows/test_execution_bindings.py`, `tests/workflows/test_baseline_reuse.py`, `tests/workflows/test_acceptance.py`, `tests/workflows/test_v2_program_bindings.py` |

- **Circular imports (Issue #11)**: Zero new imports or module dependencies.
- **File size (Issue #12)**: Net line reduction in `_managed.py`, `_engine.py`, and `tasks.py`.

## Invariant & Compatibility Matrix

| Invariant | Impact | Enforcement |
| --- | --- | --- |
| `INV-001` | Test-split isolation unchanged; `optimize` now always validates an explicit `program_id` | `tests/workflows/test_acceptance.py`, `tests/workflows/test_plan_preparation.py` |
| `INV-002` | Dataset and gold-label validation still execute during model-free `engine.tasks.create` | `tests/unit/test_program_data.py`, `tests/workflows/test_managed.py` |
| `INV-003` | `TaskDefinition` wire ID unchanged (`sprint.engine._managed.TaskDefinition`); field changes (`seed_program_id` -> `seed_spec_id`) recorded in ADR-0005 | `harness:wire-types-v1`, `tests/unit/test_storage_codec.py` |
| `INV-004` | CAS commit & `commit_id` reconciliation preserved on `tasks.create` and `programs.create` | `tests/workflows/test_managed.py`, `tests/workflows/test_plan_preparation.py` |
| `INV-010` | Multi-subprocess reopening via `engine.tasks.get(task.task_id)` preserved | `tests/workflows/test_persisted.py`, `tests/unit/test_program_assets.py` |
| `INV-011` | Breaking signature changes on `TaskRegistry.create`, `TaskPrograms.create`, `Task.optimize`; update ADR-0005 and regenerate `api-snapshot.json` | `import-linter`, `griffe:api-snapshot`, `packaging-verify` |
| `INV-012` | Run idempotency preserved via `ExecutionControl` | `tests/workflows/test_managed.py`, `tests/workflows/test_execution_bindings.py` |

## Risks / Trade-offs

- [Broad test migration across workflow tests] → Almost all workflow tests currently call `engine.tasks.create("id", task, model_profile=...)` and `task.optimize()`. Introduce a concise shared test helper (or migrate each fixture to `task = engine.tasks.create(task)` + `prog = task.programs.create(task.definition.seed_spec_id, profile)`) in the same PR so every test exercises the real decoupled flow.
- [No caller-chosen `task_id` for `tasks.create` retries] → If a host retries `engine.tasks.create` after a lost confirmation before reading `task.task_id`, it must handle orphan cleanup or persist the returned `task_id`; documented as an explicit trade-off of strict lifecycle primary-key ownership.

## Verification

```sh
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
uv run --directory packages/engine python ../../tools/harness/cli.py generate
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
