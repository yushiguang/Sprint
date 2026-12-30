# Optimization Specification

## Purpose

Defines optimizer-agnostic prompt optimization runs (with GEPA as a built-in optimizer backend under the `optimization` domain), test-split isolation, concurrent search safety, optional capture of full validation predictions, explicit baseline continuation, and baseline validation reuse.

## Requirements

### Requirement: Optimization modes and test-split isolation
`task.optimize(program_id, ..., mode="search" | "run")` SHALL return an `OptimizationPlan` whose synchronous `.execute(control=...)` supports `mode="search"` and `mode="run"`. The held-out `test` split MUST remain isolated from search, reflection, and baseline validation reuse regardless of optimizer backend (`tests/workflows/test_acceptance.py::test_run_end_to_end_workflow_requests_reports_comparison_and_no_leakage`, `INV-001`).

#### Scenario: Running optimization with held-out test split
- **Given** a `Task` with train, validation, and test splits plus configured `ModelGateway`
- **When** a caller invokes `plan = task.optimize(program_id, mode="run")` and calls `plan.execute()`
- **Then** `plan` validates test-split presence before reservation, search uses only non-test data, and `test` is evaluated strictly in the post-search stage.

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
`task.optimize(..., baseline_evaluation="auto" | "<ref>" | None)` SHALL reuse verified validation records for seed `"0"` from independent `evaluate` runs or captured `search:<run_id>:<cid>` runs matching `(program_id, model_profile_digest, dataset_version)`. Explicit mismatches MUST fail closed; `None` forces fresh evaluation (`tests/workflows/test_baseline_reuse.py`, `INV-001`, `INV-008`, `INV-012`, `INV-013`).

#### Scenario: Auto-matching a prior independent validation evaluation
- **Given** a `Program` evaluated via `task.evaluate(program_id, split="validation").execute()` on dataset version `v1`
- **When** a caller invokes `plan = task.optimize(program_id)` and `result = plan.execute()` on `v1` with the same `ModelProfile`
- **Then** `plan` reports `baseline_reuse.reused=True` with the prior run reference and baseline score, and `plan.execute()` injects the verified seed results with zero task-LM calls for candidate `"0"`.

#### Scenario: Auto-matching captured validation records from a prior optimization
- **Given** a candidate `Program` produced by a prior optimization run executed with `capture_search_predictions=True`
- **When** a caller invokes `plan = task.optimize(candidate_program_id)` on the same dataset version and `ModelProfile`
- **Then** `plan` auto-matches `search:<prior_run_id>:<cid>` and skips re-evaluating candidate `"0"` during execution.

#### Scenario: Rejecting mismatched explicit baseline reference or changed ModelProfile
- **Given** a prior validation evaluation recorded under `ModelProfile` A
- **When** a caller invokes `task.optimize(program_id_with_profile_B, baseline_evaluation="auto")` or passes the prior run ID explicitly
- **Then** `"auto"` skips the mismatched evaluation with an explicit plan reason and runs fresh seed validation, while passing the mismatched ref explicitly fails closed with a validation error.

### Requirement: Reused seed validation excluded from max_metric_calls budget
When baseline validation reuse is active, seed `"0"` evaluation SHALL consume zero task-LM calls and MUST NOT count against `max_metric_calls`. Preflight SHALL allow `max_metric_calls >= 1`, `OptimizationPlan` SHALL expose `seed_val_calls=0`, and reported `metric_calls` MUST count only newly executed evaluations (`tests/contracts/test_gepa_search.py::test_reused_seed_releases_full_max_metric_calls_budget`, `INV-005`, `INV-013`).

#### Scenario: Full search budget preserved when seed validation is reused
- **Given** a validation split of 10 samples, a matching prior validation evaluation, and `GEPAConfig(max_metric_calls=6)`
- **When** a caller runs `task.optimize(program_id, optimizer=config).execute()`
- **Then** preflight accepts `max_metric_calls=6 <= 10`, zero task-LM calls are billed for candidate `"0"`, and up to 6 new metric calls are spent exclusively on search exploration.

#### Scenario: Search validation capture compatibility with reused seed
- **Given** `RuntimeConfig(capture_search_predictions=True)` and an active baseline validation reuse
- **When** `task.optimize(program_id).execute()` completes
- **Then** `ValidationCapture` verifies candidate `"0"`'s injected scores against GEPA's validation event and seals complete validation records for candidate `"0"` and all accepted child candidates without fail-closed errors (`INV-013`).
