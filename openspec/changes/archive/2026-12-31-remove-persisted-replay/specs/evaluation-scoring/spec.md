# Spec Delta: evaluation-scoring

## MODIFIED Requirements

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
