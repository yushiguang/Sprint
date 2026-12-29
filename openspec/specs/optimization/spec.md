# Optimization Specification

## Purpose

Defines optimizer-agnostic prompt optimization runs (with GEPA as a built-in optimizer backend under the `optimization` domain), test-split isolation, concurrent search safety, optional capture of full validation predictions, and explicit baseline continuation.

## Requirements

### Requirement: Optimization modes and test-split isolation
`OptimizationEngine.optimize` SHALL support `mode="search"` (search only) and `mode="run"` (search followed by independent evaluation). The held-out test split MUST remain isolated from search and reflection regardless of optimizer backend.

#### Scenario: Running optimization with held-out test split
- **Given** a task with train, validation, and test splits plus injected `task_lm` and `reflection_lm`
- **When** a caller invokes `engine.optimize(task_id, expected_revision=view.revision, mode="run")`
- **Then** search uses only non-test data, and the test split is evaluated strictly in the independent post-search evaluation stage.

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
Specifying `baseline_program_id` SHALL launch a new optimization execution starting from that historical candidate rather than mutating or resuming internal optimizer search state.

#### Scenario: Re-optimizing from a historical candidate
- **Given** a previously persisted candidate program ID
- **When** a caller starts a new `optimize` call with `baseline_program_id`
- **Then** a new run record is created starting from the restored program without altering prior run records.
