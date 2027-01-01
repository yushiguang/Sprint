# Design: remove-persisted-replay

## Context

See `proposal.md` for motivation. Persisted replay currently spans `Task.replay`, `SprintEngine._plan_replay`, `ReplayPlan`, `workflows/evaluation.py`, `workflows/validation.py`, and `workflows/_preparation.py`, while stateless in-memory scoring already exists in `DatasetEvaluator.evaluate_predictions(...)` (`_evaluation.py`) and offline diagnostics in `diagnose_dataset(...)` (`diagnostics.py`).

## Goals / Non-Goals

**Goals:**
- Completely remove persisted replay (`mode="replay"`) from task planning, execution, persistence, evidence validation, and public API exports.
- Keep `TaskStorage` restricted to verified engine-produced execution evidence (`evaluate`, `search`, `run`).
- Preserve 100% online/offline scoring parity (`INV-008`) through stateless `DatasetEvaluator.evaluate_predictions(...)` and reuse verification.

**Non-Goals:**
- Changing `engine.tasks.create(...)` or `TaskDefinition` (PR 2).
- Changing `ModelGateway` or `ModelProfile` (PR 3).
- Removing `PredictionInput`, `DatasetEvaluator.evaluate_predictions`, or `diagnose_dataset`.

## Decisions

1. **Delete persisted replay rather than soft-deprecating it**
   - Rationale: Early development allows breaking cleanup; keeping dead persisted replay paths leaves untrusted evidence paths alive and complicates PR 2 (`seed_program_id` removal) and PR 3 (`ModelProfile` removal).
   - Alternative considered: Keep `task.replay` behind an opt-in flag; rejected because untrusted external predictions still enter `TaskStorage` and pollute `compare` / `diagnose`.

2. **Preserve stateless utilities without adding a new facade wrapper**
   - Rationale: `DatasetEvaluator.evaluate_predictions(...)` and `diagnose_dataset(...)` are already exported from `sprint.engine` and tested for exact scoring parity (`test_reference.py`, `test_evaluation_dataset.py`, `test_runtime.py`). No new wrapper class is needed.

3. **Record breaking wire & API removal in `ADR-0004`**
   - Rationale: Removing `ReplayPlan` from `WIRE_TYPES` and `sprint.engine.__all__` is a breaking change guarded by `INV-003` and `INV-011`; an explicit ADR (`architecture/adr/0004-remove-persisted-replay.md`) keeps the harness migration gates auditable.

## Blast Radius

| Module ID | Allowed Dependencies | Affected Files | Primary Tests |
| --- | --- | --- | --- |
| `storage` | `[]` | `tasks.py`, `_wire_types.py` | `tests/unit/test_storage_codec.py`, `tests/unit/test_storage_queries.py` |
| `engine` | `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization` | `__init__.py`, `_engine.py`, `plans.py`, `workflows/evaluation.py`, `workflows/validation.py`, `workflows/_preparation.py` | `tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py`, `tests/workflows/test_plan_preparation.py`, `tests/workflows/test_execution_bindings.py`, `tests/workflows/test_baseline_reuse.py`, `tests/workflows/test_classification_parity.py`, `tests/workflows/test_acceptance.py` |

- **Circular imports (Issue #11)**: Net reduction in cross-module helpers; zero new imports or cycles introduced.
- **File size (Issue #12)**: Net line deletion across `_engine.py`, `tasks.py`, `plans.py`, `workflows/evaluation.py`, and `workflows/validation.py`.

## Invariant & Compatibility Matrix

| Invariant | Impact | Enforcement |
| --- | --- | --- |
| `INV-003` | Remove `ReplayPlan` from `WIRE_TYPES` per ADR-0004; regenerate `wire-types-v1.json` with `--allow-breaking-wire-change` | `harness:wire-types-v1`, `tests/unit/test_storage_codec.py` |
| `INV-008` | Online/offline scoring parity preserved via `DatasetEvaluator.evaluate_predictions` and reuse verification | `tests/contracts/test_reference.py`, `tests/unit/test_evaluation_dataset.py`, `tests/unit/test_runtime.py`, `tests/workflows/test_baseline_reuse.py` |
| `INV-009` | Diagnostic evidence validation rejects non-`evaluate`/`search`/`run` runs (no replay sources) | `tests/unit/test_diagnostics.py`, `tests/workflows/test_persisted.py` |
| `INV-010` | Remove replay-only reopening tests from `invariants.yaml` / `test_execution_bindings.py` | `tests/workflows/test_execution_bindings.py`, `tests/workflows/test_persisted.py` |
| `INV-011` | Breaking removal of `ReplayPlan` and `Task.replay`; update `api-snapshot.json` and harness migration allowlist if checked against `0.2.0` | `import-linter`, `griffe:api-snapshot`, `packaging-verify` |
| `INV-012` | Idempotency scope covers `evaluate`, `search`, `run` | `tests/workflows/test_managed.py`, `tests/workflows/test_execution_bindings.py` |

## Risks / Trade-offs

- [Existing tests exercising `task.replay(...)` will fail until cleaned up] → Audit and migrate parity assertions in `test_classification_parity.py` / `test_plan_preparation.py` to `DatasetEvaluator.evaluate_predictions`, and delete tests that exclusively validate persisted replay.
- [`architecture/registry/invariants.yaml` references removed test nodeids] → Update `invariants.yaml` and run `tools/harness/cli.py validate` so every nodeid resolves cleanly.

## Verification

```sh
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
uv run --directory packages/engine python ../../tools/harness/cli.py generate --allow-breaking-wire-change
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
