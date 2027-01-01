# Design: gateway-budget-graceful-stop

## Context

See `proposal.md` for motivation. Key verified codebase mechanics:
- Upstream `GEPAEngine.run()` evaluates seed `"0"` before its `while not self._should_stop(state):` loop and runs each iteration `>= 1` inside `try ... except Exception: on_error ... finally: on_iteration_end` with `raise_on_exception=False`. New candidates are added to `GEPAState` strictly after 100% full validation completes (`_add_evaluated_program`).
- Today, `ModelGateway.complete()` errors always hit `_gateway_bridge.py` -> `self._on_failure(exc)` -> `ExecutionScope.record_failure(exc)` -> fatal `ExecutionErrorTracker` -> `FAILED`, discarding all previously validated candidates `[0..k]`.
- `SearchBudget.reconcile(upstream_total)` (`budget.py`) asserts `self._completed == self.admitted` and `upstream_total == self._completed + self.offset`, which would raise if a batch aborts mid-way due to gateway budget exhaustion.
- `GEPACallbackAdapter._classify_iteration` (`callbacks.py`) maps `self._budget.blocked` to `"SKIPPED"` / `skipped_iterations += 1`.
- Crucially, `modules.yaml` declares `optimization.allowed_dependencies = [storage, core, evaluation]` — `_integrations/*` MUST NOT import `sprint.engine.gateway` (`runtime`).

## Goals / Non-Goals

**Goals:**
- Provide an explicit fail-closed host gateway exception `ModelBudgetExhaustedError(ModelGatewayError)` re-exported from `sprint.engine`.
- Gracefully stop search on iteration `>= 1` when `ModelBudgetExhaustedError` is raised during `phase="SEARCHING"`, aborting remaining concurrent workers immediately, discarding incomplete batch/candidate state, preserving all previously 100%-validated candidates `[0..k]` and their `ValidationCapture` rows, and recording `stop_reason="GATEWAY_BUDGET"`.
- Enforce strict precedence `fatal error > cancellation > gateway budget > engine SearchBudget` (`INV-005`, `INV-007`) and fail closed during seed `"0"` validation or `phase="EVALUATING"`.
- Classify both engine `SearchBudget` denials and host `ModelBudgetExhaustedError` truncations as `outcome="BUDGET_EXHAUSTED"` with additive `SearchStatistics.budget_exhausted_iterations: int = 0`.
- Maintain strict module layering (`optimization` never imports `runtime`, `INV-011`).

**Non-Goals:**
- Inferring budget exhaustion from HTTP 429 or arbitrary `ModelGatewayError` messages.
- Supporting partial/incomplete results from standalone `evaluate()` or `EVALUATING` phase.

## Decisions

1. **Subclass `ModelBudgetExhaustedError(ModelGatewayError)` in `gateway.py` and re-export from `sprint.engine`**
   - Rationale: Preserves backwards compatibility for callers catching `ModelGatewayError`, reuses all structured metering fields (`usage`, `error_code`, `http_status`, `attempt_count`, etc.), and remains runtime-only (not in `WIRE_TYPES`, `INV-015`).

2. **Search-scoped abort latch in `_runtime.py` + `_gateway_bridge.py` (do NOT poison `ExecutionContext._fatal_error`)**
   - Rationale: Add `budget_exhausted` latch on `ExecutionScope` (for `phase="SEARCHING"`) and route `ModelBudgetExhaustedError` in `_gateway_bridge.py` to `on_budget_exhausted(exc)` instead of `on_failure(exc)` when `phase == "SEARCHING"` (during `phase == "EVALUATING"`, `on_budget_exhausted` delegates to `record_failure(exc)` so evaluation fails closed).
   - `ExecutionScope.should_abort()` returns `True` when `self._budget_exhausted` is set, immediately intercepting queued/parallel workers in the same search batch with `ModelRequestCancelled` (zero extra LLM calls).
   - Because the latch is scoped to `SEARCHING`, in `mode="run"` after `_seal_search` commits `[0..k]`, `EVALUATING` starts a fresh `ExecutionScope(phase="EVALUATING")`: a gateway with a search-only budget can allow post-test evaluation to succeed, while a gateway with a run-wide budget rejects the first test call locally (zero LLM cost) and terminates as `FAILED` with `run.partial.search` intact.

3. **Dependency inversion from `runtime` into `optimization` (`INV-011`)**
   - Rationale: `optimization` cannot import `runtime`. Expose read-only hooks on `ExecutionContext` (duck-typed like `context.check()` and `is_cancellation`): e.g. `context.is_budget_exhausted_error(exc) -> bool` and `context.budget_exhausted_error -> Exception | None`.
   - `SearchBudget` adds `gateway_exhausted: Exception | None = None`, `trip_gateway_budget(exc: Exception) -> None` (which sets `gateway_exhausted` and freezes `_interrupted = True`), and `reconcile(upstream_total: int) -> int`: when `gateway_exhausted` is set, verifies `upstream_total <= self._completed + self.offset` and returns `self._completed` (honest count of actually completed sample evaluations, never inflated by aborted batch slots).

4. **Coordinated mid-batch cleanup across `_SearchAdapter`, `reflection.py`, `capture.py`, `callbacks.py`, and `gepa.py`**
   - `_SearchAdapter.evaluate` & `check_batch`: When `budget.gateway_exhausted` is detected (or `context.budget_exhausted_error` is set), call `budget.trip_gateway_budget(exc)` and raise `exc` immediately after `super().evaluate(...)` so DSPy's padded failure scores never reach GEPA.
   - `ClassificationInstructionProposer.__call__` (`reflection.py`): When catching an exception matching `is_budget_exhausted(exc)` (and no fatal error / cancellation), trip `budget.trip_gateway_budget(exc)` and re-raise WITHOUT calling `self._errors.record(exc, code="PROPOSAL", ...)`.
   - `ValidationCapture` (`capture.py`): Check `self._budget.gateway_exhausted is not None` alongside `has_error` / `is_cancelled` in `remember`, `on_evaluate_end`, and `on_valset_evaluated`; on `on_evaluate_end(..., exception=...)` when `gateway_exhausted` is latched (and no fatal error), discard `_active` / `_metrics` / `_pending` cleanly without calling `_fail()`, leaving `_records` for `[0..k]` intact for `capture.finish(result.candidates)`.
   - `GEPACallbackAdapter.on_error`: Ignore `budget_exhausted` exceptions (do not call `self._errors.record(...)`) when `not has_error and not is_cancelled`. On `on_iteration_end`, if `budget.gateway_exhausted` is set, call `settle_interruption()` so `BUDGET_UPDATED` / `PROGRESS` flush exact completed scores before classifying the iteration.
   - `GEPAStopAdapter.__call__`: Strict priority: (1) `has_error`, (2) `is_cancelled` / `context.check()`, (3) `budget.gateway_exhausted` -> `stop_reason = "GATEWAY_BUDGET"`, `return True`, (4) `budget.blocked` -> `stop_reason = "BUDGET"`, (5) `control.stop_requested` -> `REQUESTED`, (6) `stop_condition` -> `CONDITION`.
   - Seed `"0"` fail-closed guard: If `ModelBudgetExhaustedError` fires during seed `"0"` evaluation (before `GEPAEngine.run()` enters its iteration loop), the exception escapes `run_gepa()` into `gepa.py`'s `except Exception as exc:` block; `_check_search_exit` runs first (checking fatal error / cancel), and then `raise` propagates the `ModelBudgetExhaustedError` -> `ExecutionFailed` (`FAILED`, no `_seal_search`).

5. **Unify budget-truncated iteration outcome to `"BUDGET_EXHAUSTED"` + additive `SearchStatistics.budget_exhausted_iterations: int = 0`**
   - Rationale: In `GEPACallbackAdapter._classify_iteration`:
     - Priority 1: `has_error` / `is_cancelled` / `buf.error_seen` -> `"INTERRUPTED"` or `"FAILED"`
     - Priority 2: `self._budget.gateway_exhausted is not None` or `self._budget.blocked is not None` -> `self.budget_exhausted_iterations += 1`, return `"BUDGET_EXHAUSTED"` (setting `buf.branch = self._budget.blocked` when blocked by `SearchBudget`, preserving existing `buf.branch` when mid-iteration gateway exhaustion occurred).
     - Priority 3+: normal merge / `buf.skipped_reason` (`"SKIPPED"`, `skipped_iterations += 1`) / accepted / rejected.
   - Keeping `skipped_iterations` and adding defaulted `budget_exhausted_iterations: int = 0` to `SearchStatistics` is a non-breaking additive Schema v2 wire update (`INV-003`).

## Blast Radius

| Module ID | Allowed Dependencies | Affected Files | Primary Tests |
| --- | --- | --- | --- |
| `runtime` | `storage` | `gateway.py`, `_gateway_bridge.py`, `_runtime.py` | `tests/unit/test_model_gateway.py`, `tests/unit/test_runtime.py`, `tests/unit/test_runtime_gateway.py` |
| `optimization` | `storage`, `core`, `evaluation` | `_integrations/budget.py`, `_integrations/callbacks.py`, `_integrations/capture.py`, `_integrations/gepa.py`, `_integrations/reflection.py` | `tests/contracts/test_gepa_search.py`, `tests/contracts/test_gepa_reflection_feedback.py`, `tests/contracts/test_search_capture.py` |
| `engine` | `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization` | `__init__.py` | `tests/workflows/test_gepa_budget_interruption.py`, `tests/workflows/test_acceptance.py`, `tests/workflows/test_managed.py` |

- **Circular imports (Issue #11)**: Zero new cross-layer imports; `optimization` communicates with `runtime` strictly through duck-typed `context` callbacks.
- **File size (Issue #12)**: Small localized additions across `gateway.py`, `_gateway_bridge.py`, `_runtime.py`, `budget.py`, `callbacks.py`, `capture.py`, `reflection.py`, and `gepa.py` (~10–30 LOC each).

## Invariant & Compatibility Matrix

| Invariant | Impact | Enforcement |
| --- | --- | --- |
| `INV-003` | Additive defaulted field `SearchStatistics.budget_exhausted_iterations = 0`; regenerate `wire-types-v1.json` without `--allow-breaking-wire-change` | `harness:wire-types-v1`, `tests/unit/test_storage_codec.py` |
| `INV-005` | Fatal error and cancellation strictly outrank `ModelBudgetExhaustedError` and `SearchBudget` in concurrent batches | `tests/contracts/test_search_capture.py`, `tests/workflows/test_gepa_budget_interruption.py` |
| `INV-007` | Non-budget `ModelGatewayError` (including HTTP 429) still fails closed; only explicit `ModelBudgetExhaustedError` triggers graceful search stop | `tests/unit/test_model_gateway.py`, `tests/workflows/test_gepa_budget_interruption.py` |
| `INV-011` | Additive export `ModelBudgetExhaustedError`; zero `optimization -> runtime` imports | `import-linter`, `griffe:api-snapshot`, `packaging-verify` |
| `INV-013` | Aborted mid-batch candidate never enters `GEPAState` or `ValidationCapture`; `metric_calls` reflects exact completed scores | `tests/contracts/test_search_capture.py`, `tests/contracts/test_gepa_search.py`, `tests/workflows/test_gepa_budget_interruption.py` |
| `INV-015` | `ModelBudgetExhaustedError` is runtime-only and rejected by storage `Codec` | `tests/unit/test_storage_codec.py` |

## Risks / Trade-offs

- [Concurrent race where worker A hits `ModelBudgetExhaustedError`, latches `should_abort()`, and worker B gets `ModelRequestCancelled` before entering `gateway.complete`] → `_gateway_bridge.py` must NOT treat scope-aborted `ModelRequestCancelled` as user-initiated cancellation (`_context._control.cancel_requested` is `False`!); `_runtime.py` already distinguishes `control.cancel_requested` from scope abort, and `ExecutionErrorTracker.is_cancelled` must only trigger on actual `ExecutionControl` cancellation (`context.check()`), never on internal worker interception triggered by `budget_exhausted`.
- [Two existing contract tests assert `outcome == "SKIPPED"` / `skipped_iterations == 1` on engine budget denial] → Explicitly update `tests/contracts/test_search_capture.py:361` and `tests/contracts/test_gepa_search.py:1546` to assert `"BUDGET_EXHAUSTED"` and `budget_exhausted_iterations == 1` (`skipped_iterations == 0`).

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
