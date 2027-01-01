# Proposal: gateway-budget-graceful-stop

## Why

Two budget-observability and resilience gaps exist during search optimization: (1) iterations truncated by `SearchBudget.admit()` after completing reflection and candidate minibatch evaluation are recorded as `outcome="SKIPPED"` (`callbacks.py`), making them indistinguishable from perfect-minibatch skips; (2) host-injected `ModelGateway` adapters own token/cost/tenant budgets unknown to the engine, yet raising `ModelGatewayError` mid-search currently aborts the entire run as `FAILED` and discards all previously 100%-validated candidates.

## What Changes

- Add `ModelBudgetExhaustedError(ModelGatewayError)` in `gateway.py` and re-export it from `sprint.engine`, giving host gateways an explicit fail-closed signal for budget/quota exhaustion distinct from transient/infrastructure errors (`INV-007`) while still recording `AttemptRecord(outcome="error")`.
- Add search-scoped gateway budget exhaustion handling in `_gateway_bridge.py` and `_runtime.py`: during `phase="SEARCHING"`, `ModelBudgetExhaustedError` trips a search-scope abort latch (`should_abort() -> True`, halting remaining concurrent workers immediately) without poisoning `ExecutionContext._fatal_error`; during `phase="EVALUATING"` (including standalone `evaluate()`), it fails fast like `ModelGatewayError`.
- Propagate gateway budget exhaustion into `optimization` (`_integrations/{budget,callbacks,capture,gepa,reflection}.py`) strictly via `context` callbacks/predicates (dependency inversion — zero `optimization -> runtime` import, preserving `INV-011`):
  - Strict precedence: `fatal error > cancellation > gateway budget > engine SearchBudget` (`INV-005`, `INV-007`).
  - If triggered during seed `"0"` validation (before baseline completes), fail closed (`FAILED`, no seal).
  - If triggered during iteration `>= 1`, cleanly discard the aborted batch/candidate from `ValidationCapture` and `GEPAEngine`, settle exact completed sample evaluations via `SearchBudget.interrupt()`, stop cleanly with `stop_reason="GATEWAY_BUDGET"`, and seal/return all previously 100%-validated candidates `[0..k]` (`INV-013`).
  - In `mode="run"`, seal search `[0..k]` first and proceed into `EVALUATING` under a fresh scope (so search-only gateway budgets can finish test evaluation, while run-wide gateway budgets reject immediately and preserve `partial.search`).
- Unify budget-truncated iteration classification (both `SearchBudget.admit()` denial and `ModelBudgetExhaustedError`) to `outcome="BUDGET_EXHAUSTED"` (distinct from `"SKIPPED"`), and add additive defaulted counter `SearchStatistics.budget_exhausted_iterations: int = 0`.

## Capabilities

### New Capabilities

### Modified Capabilities

- `model-gateway`: Define `ModelBudgetExhaustedError(ModelGatewayError)` so host gateways can explicitly distinguish budget/quota exhaustion from infrastructure faults while preserving attempt metering.
- `optimization`: Support graceful mid-search stop on `ModelBudgetExhaustedError` (`stop_reason="GATEWAY_BUDGET"`) preserving all previously validated candidates, and classify engine/gateway budget-truncated iterations as `"BUDGET_EXHAUSTED"` with `SearchStatistics.budget_exhausted_iterations`.

## Impact

- **Affected modules**: `runtime` (`gateway.py`, `_gateway_bridge.py`, `_runtime.py`), `optimization` (`_integrations/{budget,callbacks,capture,gepa,reflection}.py`), `engine` (`__init__.py`), plus `architecture/generated/*` and contract/workflow tests.
- **Impacted invariants**: `INV-003` (additive defaulted field on `SearchStatistics`), `INV-005` (cancellation/error precedence over budget), `INV-007` (strict separation of infrastructure errors vs budget exhaustion), `INV-011` (additive public export + zero `optimization -> runtime` imports), `INV-013` (no partial candidate publication, honest metric counts), `INV-015` (exception stays runtime-only).
- **Compatibility**: Additive public exception export (`ModelBudgetExhaustedError`) and additive defaulted wire field (`SearchStatistics.budget_exhausted_iterations = 0`); updates two existing contract tests asserting `"SKIPPED"` on budget denial (`test_search_capture.py`, `test_gepa_search.py`). Regenerate `architecture/generated/*` without `--allow-breaking-wire-change`.

## Non-goals

- Do NOT infer budget exhaustion from HTTP status codes (e.g., 429) or error message strings.
- Do NOT implement partial/incomplete `evaluate()` results when gateway budget runs out during `EVALUATING`.
- Do NOT change baseline reuse matching (PR 1) or `SEALING` storage deduplication (PR 2).
