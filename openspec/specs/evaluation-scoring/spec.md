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
Stateless offline scoring (`DatasetEvaluator.evaluate_predictions`) and baseline reuse verification SHALL share online scoring, policy, target, and signal semantics with zero LM calls or storage writes. Reuse MUST verify rows, sample coverage, gold, scores, objectives, and sealed `records_digest` (`tests/contracts/test_reference.py`, `tests/workflows/test_baseline_reuse.py`, INV-007, INV-008, INV-013).

#### Scenario: Replaying historical predictions
- **Given** normalized valid and invalid `PredictionInput` rows, including confidence, unavailable signals and a target absent on some rows
- **When** scoring them in reverse order via stateless `DatasetEvaluator.evaluate_predictions` without a gateway or `TaskStorage` and verifying corresponding captured validation evidence offline
- **Then** statuses, diagnostic signals and profile attribution, row and target scores, denominators, means and defined objectives agree with online results; undefined values retain their original semantics, canonical digests are order independent, and zero LM calls or storage writes occur.

#### Scenario: Rejecting stale or tampered records during baseline reuse verification
- **Given** two equally scored rows or a sparse objective and sealed validation evidence
- **When** predictions or signals are substituted without changing the mean, a sample is duplicated, gold is changed, or a stored target score, objective, summary or digest conflicts
- **Then** verification rejects that source without inference even if another digest or the aggregate score matches.

### Requirement: Explicit prediction status classification
Managed, direct and search evaluation SHALL share a controlled classification adapter and built-in gateway, retaining the stored signature but hiding parser defaults in the strict schema. Invalid responses MUST remain scored rows with explicit `PredictionStatus`; execution errors MUST abort (`tests/unit/test_program.py`, `tests/unit/test_evaluation_dataset.py`, `tests/contracts/test_gepa_search.py`, INV-002, INV-005, INV-007, INV-014).

#### Scenario: Invalid output versus execution failure
- **Given** string labels including `"1"` and `"invalid"` and scripted completions `{"label":1}`, `{}`, malformed JSON and `{"label":"invalid"}`
- **When** classifying using managed evaluation, direct evaluation and fresh seed validation
- **Then** statuses are respectively `INVALID_LABEL`, `MISSING_LABEL`, `FORMAT_ERROR` and `VALID`, without numeric coercion or denominator loss; requests contain only declared inputs and never gold fields.

#### Scenario: Infrastructure failure is not a prediction
- **Given** a transport that fails after its allowed attempts or a program or metric raising an exception
- **When** the evaluation adapter or optimizer invokes it
- **Then** the execution fails with the underlying failure and publishes no completed report for that failed evaluation.
