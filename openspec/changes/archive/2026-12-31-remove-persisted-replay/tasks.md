# Tasks

## 1. ADR and Public/Wire Surface Cleanup (`storage`, `engine`)

- [x] 1.1 Author `architecture/adr/0004-remove-persisted-replay.md` documenting removal of `Task.replay`, `ReplayPlan`, and persisted `mode="replay"` runs while preserving stateless `DatasetEvaluator.evaluate_predictions`; verify the ADR links the change and states breaking wire/API scope.
- [x] 1.2 Remove `ReplayPlan` from `packages/engine/src/sprint/engine/plans.py`, `packages/engine/src/sprint/engine/__init__.py`, and `packages/engine/src/sprint/engine/_wire_types.py`, and remove `Task.replay` from `packages/engine/src/sprint/engine/tasks.py`; verify `uv run --directory packages/engine python -c "import sprint.engine as se; assert not hasattr(se, 'ReplayPlan') and not hasattr(se.Task, 'replay')"` passes.

## 2. Remove Persisted Replay Workflows and Validation Branches (`engine`)

- [x] 2.1 Remove `SprintEngine._plan_replay` and the `replay: bool` parameter on `SprintEngine._context` (if unused outside persisted replay) in `packages/engine/src/sprint/engine/_engine.py`, and remove `replay_predictions`, `_replay_profile`, and `resolve_replay_profile` from `packages/engine/src/sprint/engine/workflows/evaluation.py`; verify `mypy src` reports no broken references in `engine`.
- [x] 2.2 Remove `validate_replay_inputs` from `packages/engine/src/sprint/engine/workflows/_preparation.py` and remove `"replay"` mode branches (`_verify_replay_candidate` and replay-mode checks in `_history` and `report_evidence`) from `packages/engine/src/sprint/engine/workflows/validation.py` so persisted diagnostic/evidence verification rejects `mode="replay"` runs cleanly; verify with targeted unit tests in `tests/unit/test_storage_codec.py` and `tests/workflows/test_baseline_reuse.py`.

## 3. Update Tests and Invariant Registry

- [x] 3.1 Migrate parity tests in `packages/engine/tests/workflows/test_classification_parity.py` to exercise stateless `DatasetEvaluator.evaluate_predictions` (preserving `INV-008`), and remove persisted-replay-only tests across `test_acceptance.py`, `test_baseline_reuse.py`, `test_execution_bindings.py`, `test_managed.py`, `test_offline_cancellation.py`, `test_persisted.py`, and `test_plan_preparation.py`; add a codec test verifying crafted `ReplayPlan` envelopes fail closed (`INV-003`, `INV-015`). Verify `uv run --directory packages/engine pytest` passes completely.
- [x] 3.2 Update `architecture/registry/invariants.yaml` (removing deleted replay test nodeids and updating `INV-003`/`INV-008`/`INV-010`/`INV-012` descriptions as needed) and `architecture/registry/modules.yaml` (if descriptions reference replay), then regenerate `architecture/generated/*` with `uv run --directory packages/engine python ../../tools/harness/cli.py generate --allow-breaking-wire-change`.

## 4. Final Verification

- [x] 4.1 Run full engine and harness checks (`ruff check src tests examples`, `mypy src`, `pytest`, `lint-imports`, `python tests/packaging/verify.py`, `python ../../tools/harness/cli.py check`, and `pytest ../../tools/harness/tests -v`) and verify all exit 0 with zero drift.

## Workflow follow-up

- Run independent audit (`sprint-auditor`) on the PR 1 diff and resolve any findings.
- Run `sprint-view-sync` and archive `openspec/changes/remove-persisted-replay` before opening/merging PR 1.
