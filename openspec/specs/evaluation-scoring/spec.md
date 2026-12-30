# Evaluation and Scoring Specification

## Purpose

Defines dataset quality preflight checks, independent program evaluation, zero-inference prediction replay, and strict separation between inputs, labels, and scoring outcomes.

## Requirements

### Requirement: Non-inferential dataset preflight validation
`validate_dataset` SHALL validate dataset structure, unique `sample_id` values, target definitions, and optional entity isolation (`group_by`) without issuing any model calls, returning a `DataQualityReport` containing `ok`, `errors`, `warnings`, `splits`, and `unavailable_checks`.

#### Scenario: Preflight validation before task creation
- **Given** a candidate `ClassificationTask` dataset and targets
- **When** a caller calls `validate_dataset(task.dataset, task.targets, program=task.program)`
- **Then** no model inference occurs and a structured `DataQualityReport` is returned (without bypassing execution-time gates).

### Requirement: Gold label exclusion from model inputs
Dataset examples MUST declare explicit model inputs via `dspy.Example(...).with_inputs(...)` so gold labels are never passed to model inference during `task.evaluate(...).execute()`, `task.optimize(...).execute()`, or baseline validation reuse verification (`tests/unit/test_evaluation_dataset.py::test_dataset_validation_rejects_missing_ids_duplicates_group_by_and_label_leak`, `INV-002`).

#### Scenario: Evaluating a program on labeled examples
- **Given** labeled examples in a dataset split and a `Program` (`ClassificationSpec × ModelProfile`)
- **When** a caller runs `task.evaluate(program_id, split="validation").execute()` or `task.optimize(program_id).execute()`
- **Then** model calls through the built-in gateway receive only declared input fields and gold labels are restricted to scoring.

### Requirement: Online evaluation and offline replay parity
`task.replay(predictions, split=...).execute()` SHALL recompute scores with zero LM calls using identical semantics to `task.evaluate(...).execute()`. Reused baseline validation records MUST pass identical offline `SampleEvaluator` score, objective, and `records_digest` checks with zero LM calls (`tests/contracts/test_reference.py::test_canonical_six_row_replay_and_order_invariance`, `tests/workflows/test_baseline_reuse.py::test_reused_records_offline_scoring_and_objective_parity`, `INV-008`).

#### Scenario: Replaying historical predictions
- **Given** previously recorded prediction outputs and matching dataset/target definitions
- **When** a caller invokes `plan = task.replay(predictions, split="validation")` and `plan.execute()`
- **Then** zero model calls are issued and the resulting `EvaluationReport` matches online evaluation scoring semantics.

#### Scenario: Rejecting stale or tampered records during baseline reuse verification
- **Given** persisted validation records whose `records_digest`, gold labels, or recomputed per-sample scores diverge from the current dataset or `EvaluationPolicy`
- **When** `task.optimize` validates those records for baseline reuse
- **Then** offline `SampleEvaluator` verification rejects them without issuing model calls (`INV-008`).

### Requirement: Explicit prediction status classification
Evaluation results SHALL distinguish invalid model outputs from model/runtime execution errors using explicit `PredictionStatus` values rather than conflating failures.

#### Scenario: Invalid output versus execution failure
- **Given** one sample yields an unparseable response and another raises a runtime/model error
- **When** evaluation records prediction outcomes
- **Then** each outcome preserves its distinct `PredictionStatus` and scoring accounts for them according to the evaluation policy.
