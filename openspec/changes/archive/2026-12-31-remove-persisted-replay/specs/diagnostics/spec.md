# Spec Delta: diagnostics

## MODIFIED Requirements

### Requirement: Validate each diagnostic source before aggregation
Diagnosis and reuse SHALL share offline verification, not eligibility rules. Persisted `task.diagnose(...)` MUST accept only verified `evaluate` or `search:<run_id>:<cid>` evidence (never `replay`), verifying Program, Spec, profile, version, split, rows, gold, digest and scores before family deduplication (`tests/unit/test_diagnostics.py`, `tests/workflows/test_persisted.py`, INV-001, INV-008, INV-009, INV-013).

#### Scenario: Distinct legitimate sources remain comparable
- **Given** two explicit `search:<run_id>:<candidate_id>` sources with different historical Programs on the same validation snapshot and a sibling candidate from one search
- **When** all records and their own bindings verify
- **Then** the sources remain diagnosable, siblings do not gain independent votes, no source is rebound to the current seed, and no prediction is recomputed by a model.

#### Scenario: One bad source invalidates the diagnosis
- **Given** an otherwise valid request with a second source whose reference is ambiguous, actual split is test, candidate differs, run mode is not `evaluate`/`search`/`run`, model digest conflicts or equally scored predictions have been exchanged
- **When** preparing diagnosis or rechecking its sealed evidence before publication
- **Then** diagnosis fails closed without silently dropping that source, publishing a sample set, or promoting search evidence to an independent report.
