# Optimization Specification

## Purpose

Defines optimizer-agnostic prompt optimization runs (with GEPA as a built-in optimizer backend under the `optimization` domain), test-split isolation, concurrent search safety, optional capture of full validation predictions, explicit baseline continuation, and baseline validation reuse.

## Requirements

### Requirement: Optimization modes and test-split isolation
`task.optimize(program_id, ..., mode="search" | "run")` SHALL require an explicit nonblank `program_id` and return an `OptimizationPlan` executed synchronously via `.execute(control=...)`. The held-out `test` split MUST stay isolated from search, reflection, and baseline reuse (`tests/workflows/test_acceptance.py`, `tests/workflows/test_plan_preparation.py`, INV-001).

#### Scenario: Running optimization with held-out test split
- **Given** a `Task` with train, validation, and test splits, a `Program` created via `task.programs.create(task.definition.seed_spec_id, profile_id)`, and a configured `ModelGateway`
- **When** a caller invokes `plan = task.optimize(program.program_id, mode="run")` and calls `plan.execute()`
- **Then** `plan` validates test-split presence before reservation, search uses only non-test data, and `test` is evaluated strictly in the post-search stage.

#### Scenario: Rejecting missing or blank program_id before reservation
- **Given** a `Task` created without any bound `Program`
- **When** a caller calls `task.optimize("")` or invokes internal `workflows/optimization.py::optimize` with a blank or unknown `program_id`
- **Then** `task.optimize` returns an invalid `OptimizationPlan(ok=False)` with an explicit error and zero storage writes or model calls, and direct execution raises `ValueError` / `ObjectNotFoundError` before reservation.

### Requirement: Safe concurrent search execution
Concurrent search evaluation MUST isolate per-thread reflection context, lock batch coordination, prevent duplicate resubmission of slow tasks, reject late results after cancellation/completion, and enforce strict output schemas.

#### Scenario: Concurrent search with slow or late task results
- **Given** an optimization run configured with concurrent search threads
- **When** a task completes slowly or returns after its batch/run is cancelled or finalized
- **Then** the slow task is not resubmitted, late results are rejected, reflection traces stay isolated per thread, and invalid outputs are handled under strict schema rules.

### Requirement: Opt-in search validation record capture
When `RuntimeConfig(capture_search_predictions=True)` is set, the engine SHALL capture already-produced full-validation predictions without issuing additional scoring or model calls.

#### Scenario: Reading captured search validation predictions after persistence
- **Given** an optimization run executed with `capture_search_predictions=True`
- **When** the task is reloaded and the caller calls `view.results.get(run_id).records(source="search", candidate_id=candidate_id)`
- **Then** captured records are returned via pagination; for runs executed without capture enabled, the API reports them as unavailable without re-running inference.

### Requirement: Baseline continuation as a new run
Launching `task.optimize(program_id, ...)` from any persisted candidate `Program` SHALL create a new optimization run starting from its restored `ClassificationSpec` (inheriting `instructions` and `demos`) and `ModelProfile` without altering prior run records (`tests/workflows/test_managed.py::test_baseline_continuation_inherits_spec_and_reuses_validation`, `INV-010`, `INV-012`).

#### Scenario: Re-optimizing from a historical candidate
- **Given** a previously persisted candidate `Program` ID produced by an earlier search
- **When** a caller creates and executes `task.optimize(candidate_program_id).execute()`
- **Then** a new run record is created starting from the restored `ClassificationSpec` and `ModelProfile` without altering prior run records.

### Requirement: Automatic and explicit baseline validation reuse (Scope I)
`task.optimize` SHALL reuse only verified validation evidence from successful `evaluate` or captured `search:<run_id>:<cid>` runs. Seed `"0"` MUST match historical Program (`prog:<run_id>:<cid>`, or `run.program_id` strictly when `cid == "0"`), Spec, `model_id`, current `model_fingerprint`, dataset version, validation split, and candidate (`tests/workflows/test_baseline_reuse.py`, INV-001, INV-008, INV-010, INV-012, INV-013). Uncaptured search runs SHALL be skipped silently in `auto` mode.

#### Scenario: Auto-matching a prior independent validation evaluation
- **Given** valid validation evidence and a newer corrupt source at the pinned revision
- **When** planning in `auto` mode
- **Then** the planner scans newest first, warns about the skipped corrupt source, selects the newest verified match and pins its reference, digest and offline score, or records a fresh decision if none qualifies.

#### Scenario: Auto-matching captured validation records from a prior optimization
- **Given** a verified captured candidate with inherited instructions and demos
- **When** planning continuation from its Program (`prog:<run_id>:<cid>`) and executing with unchanged evidence
- **Then** `search:<run_id>:<cid>` supplies complete seed outputs, scores and sparse objectives with no seed model calls, preserving the candidate's rules and historical identity.

#### Scenario: Reusing a prior search baseline from the original seed program_id
- **Given** a bound seed `Program` (`prog-<seed>`) that completed a successful `optimize(mode="search" | "run")` with `capture_search_predictions=True` as `<prev_run_id>`
- **When** planning a subsequent `task.optimize(prog-<seed>, ...)` in `auto` mode or with explicit `baseline_evaluation="search:<prev_run_id>:0"` under unchanged dataset version, `model_id`, `inference`, and `model_fingerprint`
- **Then** `plan.ok` is `True`, `plan.baseline_reuse.reused` is `True`, `plan.baseline_reuse.source_kind == "search"`, `plan.baseline_reuse.source_ref == "search:<prev_run_id>:0"`, `plan.budget.seed_val_calls == 0`, and execution performs zero seed validation task-LM calls.

#### Scenario: Rejecting non-baseline candidates or drifted spec, inference, or model_fingerprint for original seed
- **Given** a successful captured search `<prev_run_id>` started from `prog-<seed>` that accepted candidate `"1"` (`prog:<prev_run_id>:1`)
- **When** a caller requests `baseline_evaluation="search:<prev_run_id>:1"` with `prog-<seed>`, OR changes `spec`, `inference`, or gateway `ModelCapabilities` (`revision` / `supports_response_schema`) and plans with `auto` or explicit `search:<prev_run_id>:0`
- **Then** non-baseline explicit reuse fails closed with a `program_id` mismatch, changed `spec` or `inference` fails closed without cross-Program reuse, and changed `model_fingerprint` skips with `model_fingerprint_mismatch` in `auto` mode and fails closed in explicit mode.

#### Scenario: Silently skipping uncaptured prior searches in auto mode
- **Given** a successful search `<uncaptured_run_id>` started from `prog-<seed>` with `RuntimeConfig(capture_search_predictions=False)` and no other validation evidence
- **When** planning `task.optimize(prog-<seed>, baseline_evaluation="auto")`
- **Then** `plan.baseline_reuse.reused` is `False`, `plan.baseline_reuse.reason == "no_matching_validation"`, and `plan.warnings` contains no `verification_failed` warning for `<uncaptured_run_id>`; if an older captured search or evaluation exists, `auto` selects that older verified source cleanly.

#### Scenario: Rejecting mismatched explicit baseline reference or changed ModelProfile
- **Given** an ambiguous reference, mismatched `InferenceSpec` or `ModelCapabilities` (`revision` or `supports_response_schema`), failed source, or test report presented as validation
- **When** requesting that reference explicitly
- **Then** the Plan is invalid rather than falling back; `None` independently forces a fresh seed even when a valid source exists.

#### Scenario: A selected source cannot change at execution
- **Given** a valid auto selection and another eligible older source
- **When** the selected source fails a single read or its digest changes on execution
- **Then** execution rejects before reservation and model calls, requires replanning and never silently switches or recomputes. A previously committed identical request instead returns its original result without reselection.

### Requirement: Reused seed validation excluded from max_metric_calls budget
`max_metric_calls` MUST cap new search sample evaluations. A verified reused seed SHALL cost zero new evaluations and task-LM requests, accept a positive integer budget and expose `seed_val_calls=0`. Fresh validation SHALL charge its size once and require a budget exceeding that size. Capture and offline checks MUST NOT charge again (`tests/contracts/test_gepa_search.py`, `tests/contracts/test_search_capture.py`, INV-005, INV-008, INV-013).

#### Scenario: Full search budget preserved when seed validation is reused
- **Given** ten reused validation rows, `max_metric_calls=6`, `reflection_minibatch_size=1`, and an improving child
- **When** parent and child each consume one evaluation and the ten-row validation cannot fit
- **Then** stop with `BUDGET` at two new scores, no child validation dispatch and only the seed retained; at budget 12 the same child fits exactly and consumes 12 total new scores.

#### Scenario: Search validation capture compatibility with reused seed
- **Given** capture enabled and precomputed seed records
- **When** official validation events deliver seed and accepted children
- **Then** `ValidationCapture` verifies the injected seed against its event and publishes complete adopted validation only, never a probe, rejected proposal, missing row or partial candidate.

### Requirement: Seal captured validation with per-candidate integrity
The engine SHALL commit the sealed search, validation references and independent per-candidate record digests in the same CAS. It MUST reject inconsistent or conflicting records, scores and bindings (`tests/workflows/test_persisted.py`, `tests/contracts/test_search_capture.py`, INV-004, INV-005, INV-013).

#### Scenario: Concurrent capture cannot publish a mixed batch
- **Given** overlapping validation workers, a merge probe and a barrier during staging
- **When** cancellation wins or one row belongs to another candidate
- **Then** no incomplete evidence becomes reachable; a clean run binds each adopted candidate to precisely its validation rows and digest with no test or probe rows.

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

### Requirement: Preserve official search semantics
Both seed paths SHALL retain the official GEPA loop, selection, reflection filtering and full-validation acceptance (`tests/contracts/test_gepa_reflection_feedback.py`, `tests/contracts/test_gepa_search.py`, INV-001, INV-006, INV-007).

#### Scenario: Budget integration does not change proposal inputs
- **Given** matching fresh and verified seed outputs, a fixed RNG seed and enough capacity for the same exploration batches
- **When** the official optimizer selects parents and builds a reflection prompt
- **Then** selection and lineage agree, nested diagnostics and test examples are absent from reflection, and original evidence remains intact.

### Requirement: Reflection isolation from InferenceSpec
During prompt optimization, the reflection LM MUST NOT see, receive, or propose modifications to `InferenceSpec` or `model_id`. All candidate `Program`s produced by a search run MUST inherit the baseline `Program`'s exact `(model_id, inference)` unchanged (`tests/contracts/test_gepa_reflection_feedback.py`, `tests/workflows/test_managed.py`, INV-006, INV-010).

#### Scenario: InferenceSpec excluded from reflection prompts and inherited by candidates
- **Given** an optimization run whose seed `Program` has `model_id="m1"` and `InferenceSpec(temperature=0.35, max_tokens=256, reasoning_effort="low")`
- **When** GEPA constructs reflection inputs and accepts a derived candidate `Program`
- **Then** the reflection `ModelRequest` messages contain zero `InferenceSpec` parameter names/values or `model_id` metadata, and the accepted child `Program` persists the exact same `(model_id, inference)` as the seed `Program`.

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
