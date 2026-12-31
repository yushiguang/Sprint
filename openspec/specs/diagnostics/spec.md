# Diagnostics Specification

## Purpose

Defines diagnostic evidence selection, family deduplication, review-decision workflows, and immutable dataset snapshot creation for human-in-the-loop curation under the `diagnostics` domain.

## Requirements

### Requirement: Explicit evidence-based diagnostics and deduplication
`task.diagnose(SampleSetPlan(...))` SHALL return a read-only `DiagnosticPlan` whose synchronous `.execute()` reads explicit sealed evidence matching `(program_id, model_profile_digest, dataset_version)` and deduplicates repeated sources by `family_id`. Multiple candidates from one search MUST NOT count as independent sources (`tests/unit/test_search_diagnostics.py::test_validation_plan_requires_explicit_search_refs[refs0]`, `INV-009`, `INV-013`).

#### Scenario: Diagnosing from captured search validation records
- **Given** a run with captured search predictions on dataset version `v1`
- **When** a caller invokes `plan = task.diagnose(SampleSetPlan(split="validation", source_refs=(f"search:{run_id}:{candidate_id}",), policy=policy))` and `plan.execute()`
- **Then** diagnostics read only version-matching sealed records and never auto-relabel, retrain, or re-evaluate.

### Requirement: Signal-appropriate uncertainty diagnostics
`LOW_MARGIN` diagnostics SHALL require complete, comparable class probabilities; when only scalar confidence is available, `LOW_CONFIDENCE` SHALL be used instead.

#### Scenario: Confidence-only prediction records
- **Given** prediction records carrying confidence scores without complete comparable class probabilities
- **When** dataset diagnostics run
- **Then** the diagnostic policy uses `LOW_CONFIDENCE` signals and does not fabricate margin scores.

### Requirement: Non-destructive review and snapshot versioning
`SUSPECTED_LABEL` findings SHALL remain advisory and MUST NOT alter gold labels automatically. `task.datasets.apply_reviews(...)` and `task.datasets.add_samples(...)` MUST create new immutable dataset snapshots while preserving prior revisions and keeping diagnostic labels external to `ClassificationSpec` and `Program` (`tests/workflows/test_managed.py::test_apply_reviews_and_add_samples_workflow`, `INV-002`, `INV-009`).

#### Scenario: Applying human review decisions
- **Given** a diagnostic report containing `SUSPECTED_LABEL` items on dataset `v1`
- **When** a caller submits human rulings via `task.datasets.apply_reviews(decisions).execute()`
- **Then** a new versioned dataset snapshot (`v2`) is recorded, historical snapshots remain unchanged, and existing `ClassificationSpec`/`Program` assets are unmodified.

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

### Requirement: Reviews and additions protect the training boundary
Review preparation and execution SHALL validate membership against the supplied train snapshot and preserve normalized input, gold-field and group isolation. Actual data edits MUST create a distinct immutable version without modifying the historical dataset, Program or Spec (`tests/unit/test_diagnostic_sample_sets.py`, `tests/unit/test_program_data.py`, `tests/workflows/test_managed.py`, INV-002, INV-004, INV-009).

#### Scenario: Reject out-of-snapshot reviews and duplicate additions
- **Given** a validation-only review member, an ID already present in another split, or a new example exposing a gold field via `with_inputs`
- **When** planning a train relabel or sample addition for each case
- **Then** the Plan is invalid before writing anything; a valid train decision produces a new version and preserves the old labels.
