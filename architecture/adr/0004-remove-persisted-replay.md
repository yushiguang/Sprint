# ADR-0004: Remove persisted replay from managed tasks

- **Status:** Accepted
- **Date:** 2026-12-31
- **Related:** `openspec/changes/remove-persisted-replay`
- **Amends:** [ADR-0003](0003-v02-execution-integrity.md) §1 (removes one additional wire ID from persistence).

## Context

Persisted `task.replay(...)` allows external, unverified predictions to be committed into `TaskStorage` as `RunRecord` (`mode="replay"`) and `EvaluationReport` entries without verifiable `(ClassificationSpec, ModelProfile)` provenance. Because the engine cannot prove which prompt, model, or decoding parameters produced those predictions, persisted replay runs introduce low-trust evidence into task comparisons and diagnostics while adding substantial branching across planning, validation, and profile-binding code.

Meanwhile, stateless, zero-LM, non-persisted utilities already exist (`DatasetEvaluator.evaluate_predictions(...)` and `diagnose_dataset(...)`) so host applications can score or diagnose external predictions in memory without writing to `TaskStorage`.

## Decision

### 1. Remove persisted replay entrypoints and workflow branches (INV-008, INV-009, INV-010, INV-011, INV-012)

Remove persisted replay from the managed task API and engine internals:

- Delete `ReplayPlan` from `packages/engine/src/sprint/engine/plans.py` and its top-level re-export from `sprint.engine.__all__` (`__init__.py`).
- Delete `Task.replay(...)` from `packages/engine/src/sprint/engine/tasks.py`.
- Delete `SprintEngine._plan_replay(...)` and the `replay` parameter on `SprintEngine._context(...)` in `packages/engine/src/sprint/engine/_engine.py`.
- Delete `replay_predictions(...)`, `_replay_profile(...)`, and `resolve_replay_profile(...)` from `packages/engine/src/sprint/engine/workflows/evaluation.py`.
- Delete `validate_replay_inputs(...)` from `packages/engine/src/sprint/engine/workflows/_preparation.py`.
- Remove `"replay"` mode branches in `packages/engine/src/sprint/engine/workflows/validation.py` (`_history`, `report_evidence`, and `_verify_replay_candidate`) so persisted evidence verification and `task.diagnose(...)` reject `mode="replay"` runs cleanly.

### 2. Remove `ReplayPlan` from the wire admission table (INV-003, INV-015)

Of the entries in `sprint.engine._wire_types.WIRE_TYPES`, remove **only** this one wire ID:

| Wire ID | Reason for removal |
| --- | --- |
| `sprint.engine.plans.ReplayPlan` | Preflight plan for removed persisted `task.replay(...)` workflow; must no longer be persisted or decoded. |

Regenerate `architecture/generated/wire-types-v1.json` once with `tools/harness/cli.py generate --allow-breaking-wire-change` after confirming no other breaking wire differences exist. Subsequent `harness check` runs MUST use no bypass flag.

### 3. Preserve stateless offline utilities (INV-008)

Retain `DatasetEvaluator.evaluate_predictions(...)`, `PredictionInput`, and `diagnose_dataset(...)` unchanged. Host applications continue to score and diagnose external predictions in memory with zero LM calls and zero storage writes.

## Consequences

- **Breaking API & wire change:** Early-development removal of `ReplayPlan`, `Task.replay`, and persisted `mode="replay"` runs. Existing tests exercising persisted replay are removed or migrated to stateless `DatasetEvaluator.evaluate_predictions(...)`.
- **Stronger evidence integrity:** `TaskStorage` holds only verified engine-produced execution evidence (`evaluate`, `search`, `run`).
- **Smaller blast radius for follow-up refactors:** Simplifies subsequent task-creation (`decouple-task-creation-and-engine-ids`) and gateway (`invert-model-gateway-and-inference-spec`) changes.
