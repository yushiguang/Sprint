# Tasks

## 1. Host Gateway Budget Exception & Search-Scoped Abort Latch (`runtime`, `engine`)

- [x] 1.1 Define `ModelBudgetExhaustedError(ModelGatewayError)` in `packages/engine/src/sprint/engine/gateway.py` (exported in `__all__` and re-exported in `packages/engine/src/sprint/engine/__init__.py`; not admitted into `_wire_types.py`, `INV-007`, `INV-011`, `INV-015`).
- [x] 1.2 Update `packages/engine/src/sprint/engine/_gateway_bridge.py` and `packages/engine/src/sprint/engine/_runtime.py` so `ModelBudgetExhaustedError` records `AttemptRecord(outcome="error")` and routes to a search-scoped `ExecutionScope.record_budget_exhausted(exc)` latch during `phase="SEARCHING"` (flipping `scope.should_abort()` to `True` without setting `_context._fatal_error` or marking user cancellation), while delegating to `record_failure(exc)` during `phase="EVALUATING"` (`INV-005`, `INV-007`, `INV-014`).
- [x] 1.3 Expose read-only dependency-inversion hooks on `ExecutionContext` (e.g. `is_budget_exhausted_error(exc)` and `budget_exhausted_error` for the active search scope) so `optimization` never imports `runtime` (`INV-011`).

## 2. Graceful Search Stop and Unified `BUDGET_EXHAUSTED` Outcome (`optimization`)

- [x] 2.1 Extend `SearchBudget` in `packages/engine/src/sprint/engine/_integrations/budget.py` with `gateway_exhausted: Exception | None = None`, `trip_gateway_budget(exc)`, and interrupted reconciliation in `reconcile(upstream_total)` verifying `upstream_total <= self._completed + self.offset` and returning exact completed sample evaluations (`INV-013`).
- [x] 2.2 Update `packages/engine/src/sprint/engine/_integrations/capture.py` (`ValidationCapture`) and `packages/engine/src/sprint/engine/_integrations/reflection.py` (`ClassificationInstructionProposer`) to recognize gateway budget exhaustion cleanly: discard incomplete batch/candidate state without recording a fatal error while keeping `[0..k]` captured validation rows intact (`INV-007`, `INV-013`).
- [x] 2.3 Update `packages/engine/src/sprint/engine/_integrations/callbacks.py` (`SearchStatistics`, `GEPACallbackAdapter`, `GEPAStopAdapter`) and `packages/engine/src/sprint/engine/_integrations/gepa.py` (`_SearchAdapter`, `extract_gepa_result`, `search`) to:
  - add defaulted `SearchStatistics.budget_exhausted_iterations: int = 0` (`INV-003`);
  - classify both engine `SearchBudget.blocked` and `budget.gateway_exhausted` truncations as `outcome="BUDGET_EXHAUSTED"` (`budget_exhausted_iterations += 1`), reserving `"SKIPPED"` for non-budget skips;
  - enforce strict precedence `fatal error > cancellation > gateway budget (stop_reason="GATEWAY_BUDGET") > engine SearchBudget (stop_reason="BUDGET")` (`INV-005`, `INV-007`);
  - fail closed (`ExecutionFailed` / `FAILED`) if `ModelBudgetExhaustedError` occurs before seed `"0"` completes (`INV-013`).

## 3. Contract, Unit, and Workflow Tests & Generated Views (`runtime`, `optimization`, `engine`)

- [x] 3.1 Update the two existing engine-budget assertions in `packages/engine/tests/contracts/test_search_capture.py` and `packages/engine/tests/contracts/test_gepa_search.py` from `"SKIPPED"` / `skipped_iterations == 1` to `"BUDGET_EXHAUSTED"` / `budget_exhausted_iterations == 1` (`skipped_iterations == 0`).
- [x] 3.2 Add unit/contract/workflow tests in `tests/unit/test_model_gateway.py`, `tests/unit/test_storage_codec.py`, `tests/contracts/test_search_capture.py`, and `tests/workflows/test_gepa_budget_interruption.py` covering:
  - `ModelBudgetExhaustedError` metering, codec rejection (`INV-015`), and non-budget HTTP 429 `ModelGatewayError` still failing closed (`INV-007`);
  - mid-iteration exhaustion during minibatch, reflection, and full validation preserving `[0..k]` candidates, `ValidationCapture`, `stop_reason="GATEWAY_BUDGET"`, `outcome="BUDGET_EXHAUSTED"`, and exact `metric_calls` (`INV-013`);
  - seed `"0"` exhaustion failing closed (`FAILED`, unsealed);
  - concurrent fatal error and user cancellation strictly winning over `ModelBudgetExhaustedError` (`INV-005`, `INV-007`);
  - `mode="run"` sealing `[0..k]` before `EVALUATING` (succeeding if gateway allows `EVALUATING`, or failing with intact `run.partial.search` if gateway rejects `EVALUATING`);
  - standalone `evaluate()` failing closed on `ModelBudgetExhaustedError`.
- [x] 3.3 Regenerate `architecture/generated/*` via `uv run --directory packages/engine python ../../tools/harness/cli.py generate` (verifying non-breaking additive API & wire updates).

## 4. Final Verification

- [x] 4.1 Run full engine and harness checks (`uv run --directory packages/engine ruff check src tests examples`, `mypy src`, `pytest`, `lint-imports`, `python tests/packaging/verify.py`, `python ../../tools/harness/cli.py check`, `pytest ../../tools/harness/tests -v`) and verify all exit 0 with zero drift.

## Workflow follow-up

- Run independent audit (`sprint-auditor`) on the PR 3 diff and resolve any findings.
- Run `sprint-view-sync` and archive `openspec/changes/gateway-budget-graceful-stop` before merging PR 3.
