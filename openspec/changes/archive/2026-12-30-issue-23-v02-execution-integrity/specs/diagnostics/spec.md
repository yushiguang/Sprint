## ADDED Requirements

### Requirement: Validate each diagnostic source before aggregation
Diagnosis and reuse SHALL share offline verification, not eligibility rules. Check each source's historical Program, Spec, profile, dataset version, actual partition, run, candidate, row structure, samples, gold, sealed digest and score summaries before family deduplication (`tests/unit/test_diagnostics.py`, `tests/unit/test_search_diagnostics.py`, `tests/workflows/test_persisted.py`, INV-001, INV-008, INV-009, INV-013).

#### Scenario: Distinct legitimate sources remain comparable
- **Given** two explicit `search:<run_id>:<candidate_id>` sources with different historical Programs on the same validation snapshot and a sibling candidate from one search
- **When** all records and their own bindings verify
- **Then** the sources remain diagnosable, siblings do not gain independent votes, no source is rebound to the current seed, and no prediction is recomputed by a model.

#### Scenario: One bad source invalidates the diagnosis
- **Given** an otherwise valid request with a second source whose reference is ambiguous, actual split is test, candidate differs, model digest conflicts or equally scored predictions have been exchanged
- **When** preparing diagnosis or rechecking its sealed evidence before publication
- **Then** diagnosis fails closed without silently dropping that source, publishing a sample set, or promoting search evidence to an independent report.

### Requirement: Reviews and additions protect the training boundary
Review preparation and execution SHALL validate membership against the supplied train snapshot and preserve normalized input, gold-field and group isolation. Actual data edits MUST create a distinct immutable version without modifying the historical dataset, Program or Spec (`tests/unit/test_diagnostic_sample_sets.py`, `tests/unit/test_program_data.py`, `tests/workflows/test_managed.py`, INV-002, INV-004, INV-009).

#### Scenario: Reject out-of-snapshot reviews and duplicate additions
- **Given** a validation-only review member, an ID already present in another split, or a new example exposing a gold field via `with_inputs`
- **When** planning a train relabel or sample addition for each case
- **Then** the Plan is invalid before writing anything; a valid train decision produces a new version and preserves the old labels.
