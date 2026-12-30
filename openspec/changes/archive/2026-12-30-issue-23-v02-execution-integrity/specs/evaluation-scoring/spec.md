## MODIFIED Requirements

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

### Requirement: Online evaluation and offline replay parity
Replay and reuse verification SHALL share online scoring, policy, targets and signal semantics without LM binding or inference. Reuse MUST verify row structure, exact sample coverage, gold, target scores, mean, applicable sparse objectives and every sealed `records_digest` (`tests/contracts/test_reference.py`, `tests/unit/test_evaluation_metrics.py`, `tests/workflows/test_baseline_reuse.py`, INV-007, INV-008, INV-013).

#### Scenario: Replaying historical predictions
- **Given** normalized valid and invalid predictions, including confidence, unavailable signals and a target absent on some rows
- **When** replaying in reverse order without a gateway and verifying the corresponding captured validation evidence offline
- **Then** statuses, diagnostic signals and profile attribution, row and target scores, denominators, means and defined objectives agree with online results; undefined values retain their original semantics and canonical digests are order independent.

#### Scenario: Rejecting stale or tampered records during baseline reuse verification
- **Given** two equally scored rows or a sparse objective and sealed validation evidence
- **When** predictions or signals are substituted without changing the mean, a sample is duplicated, gold is changed, or a stored target score, objective, summary or digest conflicts
- **Then** verification rejects that source without inference even if another digest or the aggregate score matches.
