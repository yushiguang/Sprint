## Why

Persisted `task.replay(...)` allows external, unverified predictions to be committed into `TaskStorage` as `RunRecord` (`mode="replay"`) and `EvaluationReport` entries without verifiable `(ClassificationSpec, ModelProfile)` provenance. Because the engine cannot prove which prompt, model, or decoding parameters produced those predictions, persisted replay runs introduce low-trust evidence into task comparisons and diagnostics while adding substantial branching across planning, validation, and profile-binding code. Removing persisted replay while retaining stateless in-memory utilities keeps the task ledger strictly trustworthy and simplifies subsequent task-creation and gateway refactors (Phase 1 of 3).

## What Changes

- **BREAKING**: Remove persisted replay from the managed task API: delete `Task.replay(...)`, `SprintEngine._plan_replay(...)`, `ReplayPlan` (and its top-level export in `sprint.engine`), `workflows/evaluation.py::replay_predictions`, `_replay_profile`, and `resolve_replay_profile`.
- **BREAKING**: Remove `"replay"` as a persisted `RunRecord.mode` and delete replay-specific verification/loading branches in `workflows/validation.py` (`_history`, `report_evidence`, `_verify_replay_candidate`) and `workflows/_preparation.py` (`validate_replay_inputs`).
- **BREAKING**: Remove `("sprint.engine.plans", "ReplayPlan", "dataclass")` from `sprint.engine._wire_types.WIRE_TYPES` (requires a new ADR under `architecture/adr/` and `--allow-breaking-wire-change` when regenerating `architecture/generated/wire-types-v1.json`).
- Retain stateless, zero-LM, non-persisted utility APIs (`DatasetEvaluator.evaluate_predictions(...)` and `diagnose_dataset(...)`) so host applications can still score or diagnose external predictions in memory without writing to `TaskStorage`.
- Update `INV-008`, `INV-010`, and `INV-012` test suites and `architecture/registry/invariants.yaml` to cover stateless offline parity and persisted `evaluate`/`search`/`run` workflows without persisted replay.

## Capabilities

### Modified Capabilities

- `task-management`: Remove persisted `replay` from two-stage Plan execution, request-identity idempotency, and wire/API admission gates.
- `evaluation-scoring`: Restrict offline replay to the stateless in-memory `DatasetEvaluator.evaluate_predictions` utility while preserving exact scoring parity and offline reuse verification.
- `diagnostics`: Restrict persisted `task.diagnose(...)` evidence sources strictly to verified engine-produced `evaluate` and `search:<run_id>:<cid>` records (no persisted replay sources).

## Impact

- **Affected modules**: `storage` (`tasks.py`, `_wire_types.py`), `engine` (`__init__.py`, `_engine.py`, `plans.py`, `workflows/evaluation.py`, `workflows/validation.py`, `workflows/_preparation.py`), plus `architecture/` registry/ADR/generated artifacts and engine tests.
- **Impacted invariants**: `INV-003` (wire removal of `ReplayPlan`), `INV-008` (offline scoring parity via stateless `DatasetEvaluator.evaluate_predictions` and reuse verification), `INV-009` (diagnostic source validation), `INV-010` (remove replay-only reopening tests), `INV-011` (public API removal of `ReplayPlan` and `Task.replay`), `INV-012` (idempotency scope narrowed to `evaluate`, `search`, `run`), `INV-015` (pure-JSON persistence).
- **Compatibility**: Early-development **BREAKING** public API and Schema v2 wire change; requires documenting an ADR (`architecture/adr/0004-remove-persisted-replay.md`) before implementation and regenerating `architecture/generated/*` via harness CLI.

## Non-goals

- Do NOT modify `engine.tasks.create(...)` signature or `TaskDefinition.seed_program_id` (deferred to PR 2: `decouple-task-creation-and-engine-ids`).
- Do NOT remove or invert built-in `ModelGateway` / `ModelProfile` (deferred to PR 3: `invert-model-gateway-and-inference-spec`).
- Do NOT remove stateless `DatasetEvaluator.evaluate_predictions(...)`, `PredictionInput`, or `diagnose_dataset(...)`.
