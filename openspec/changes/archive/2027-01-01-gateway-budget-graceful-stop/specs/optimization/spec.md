# Spec Delta: optimization

## MODIFIED Requirements

### Requirement: Whole-batch search admission and honest estimates
A run-local budget SHALL atomically admit parent, child, merge probe and full validation batches before dispatch, stopping as `BUDGET` without fallback when capacity is insufficient. Iterations truncated by engine `SearchBudget` or host `ModelBudgetExhaustedError` MUST record `outcome="BUDGET_EXHAUSTED"` and increment `SearchStatistics.budget_exhausted_iterations` (reserving `"SKIPPED"` for non-budget skips), with honest counts (`tests/contracts/test_gepa_search.py`, `tests/contracts/test_search_capture.py`, INV-001, INV-003, INV-005, INV-007, INV-013, INV-014).

#### Scenario: No merge fallback or parallel overspend
- **Given** remaining capacity one below a scheduled merge probe or full batch, or competing batches sharing one remainder
- **When** work is requested through the real optimizer
- **Then** no unfunded row starts, no denied merge falls through to reflection, late results cannot contaminate captured state, actual counts agree, the truncated iteration records `outcome="BUDGET_EXHAUSTED"` (`budget_exhausted_iterations == 1`, `skipped_iterations == 0`), and accepted cancellation or genuine runtime failure takes precedence over budget termination.

#### Scenario: Seed, exploration and independent tests are distinct
- **Given** validation size two, test size three and budget ten
- **When** planning a fresh run and a reused run and evaluating three candidates after search
- **Then** seed and exploration capacity are respectively `2 + 8` and `0 + 10`; post-tests account for all nine rows outside search. Estimates cover all possible candidates, omit post-tests for search-only mode and do not promise an HTTP limit.

## ADDED Requirements

### Requirement: Graceful search stop on host ModelGateway budget exhaustion
During `phase="SEARCHING"` on iteration `>= 1`, `ModelBudgetExhaustedError` SHALL abort remaining concurrent search workers, discard the incomplete batch/candidate without contaminating `GEPAState` or `ValidationCapture`, record `outcome="BUDGET_EXHAUSTED"` with exact completed scores, and seal previously 100%-validated candidates `[0..k]` with `stop_reason="GATEWAY_BUDGET"`. Fatal errors and cancellation MUST take precedence, and exhaustion during seed `"0"` or `EVALUATING` MUST fail closed (`tests/contracts/test_search_capture.py`, `tests/workflows/test_gepa_budget_interruption.py`, INV-005, INV-007, INV-011, INV-013).

#### Scenario: Mid-iteration gateway budget exhaustion preserves previously validated candidates
- **Given** a `mode="search"` run with `capture_search_predictions=True` where seed `"0"` (and optionally candidate `"1"`) completed 100% validation
- **When** the host `ModelGateway` raises `ModelBudgetExhaustedError` during reflection, minibatch evaluation, or full validation of a subsequent proposal
- **Then** remaining in-flight/queued workers in the active search scope abort immediately, the incomplete candidate is discarded, `ValidationCapture` contains only `[0..k]`, the truncated iteration records `outcome="BUDGET_EXHAUSTED"`, `result.statistics.stop_reason == "GATEWAY_BUDGET"`, `result.statistics.metric_calls` equals actual completed sample scores, and the run commits as `SUCCEEDED`.

#### Scenario: Gateway budget exhaustion during seed validation fails closed
- **Given** a fresh optimization run whose seed `"0"` validation has not completed
- **When** the host `ModelGateway` raises `ModelBudgetExhaustedError` during seed validation
- **Then** execution fails closed with `ExecutionFailed` (cause `ModelBudgetExhaustedError`), `RunRecord.status == "FAILED"`, and no search candidates or sealed search are published.

#### Scenario: Fatal error or cancellation wins over concurrent gateway budget exhaustion
- **Given** a concurrent search batch (`num_threads >= 2`) where one worker encounters a non-budget `ModelGatewayError` / runtime exception or `ExecutionControl.request_cancel()` is accepted
- **When** another worker in the same batch raises `ModelBudgetExhaustedError`
- **Then** the fatal error (`ExecutionFailed` / `FAILED`) or cancellation (`ExecutionCancelled` / `CANCELLED`) takes strict precedence and the run never degrades to a `SUCCEEDED` `GATEWAY_BUDGET` stop.

#### Scenario: mode="run" seals search before entering EVALUATING under a fresh scope
- **Given** a `mode="run"` optimization whose search phase stops with `GATEWAY_BUDGET` after validating candidates `[0..k]`
- **When** `_seal_search` completes and the engine enters `phase="EVALUATING"`
- **Then** `sealed_searches[run_id]` and candidate assets `[0..k]` are already committed; if the host gateway allows `phase="EVALUATING"` requests the run completes as `SUCCEEDED`, and if the host gateway rejects the first `EVALUATING` request with `ModelBudgetExhaustedError` the run terminates as `FAILED` with `run.partial.search` intact for subsequent test evaluation.
