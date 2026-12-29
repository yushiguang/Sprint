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
Dataset examples MUST declare explicit model inputs via `dspy.Example(...).with_inputs(...)` so gold labels are never passed to model inference.

#### Scenario: Evaluating a program on labeled examples
- **Given** labeled examples in a dataset split
- **When** the engine executes `evaluate_program` or optimization
- **Then** model calls receive only declared input fields and gold labels are restricted to scoring.

### Requirement: Online evaluation and offline replay parity
`replay_predictions` SHALL recompute scores over historical predictions with zero model inference using the same scoring semantics as online `evaluate_program`.

#### Scenario: Replaying historical predictions
- **Given** previously recorded prediction outputs and matching dataset/target definitions
- **When** a caller invokes `replay_predictions`
- **Then** no model calls are issued and the resulting `EvaluationReport` matches online evaluation scoring semantics.

### Requirement: Explicit prediction status classification
Evaluation results SHALL distinguish invalid model outputs from model/runtime execution errors using explicit `PredictionStatus` values rather than conflating failures.

#### Scenario: Invalid output versus execution failure
- **Given** one sample yields an unparseable response and another raises a runtime/model error
- **When** evaluation records prediction outcomes
- **Then** each outcome preserves its distinct `PredictionStatus` and scoring accounts for them according to the evaluation policy.
