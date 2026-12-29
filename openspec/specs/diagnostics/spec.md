# Diagnostics Specification

## Purpose

Defines diagnostic evidence selection, family deduplication, review-decision workflows, and immutable dataset snapshot creation for human-in-the-loop curation under the `diagnostics` domain.

## Requirements

### Requirement: Explicit evidence-based diagnostics and deduplication
`diagnose` and `SampleSetPlan` SHALL operate on explicit sealed evidence sources matching the target dataset version and deduplicate repeated sources by `family_id`. Multiple candidates from the same search run MUST NOT be treated as independent sources.

#### Scenario: Diagnosing from captured search validation records
- **Given** a run with captured search predictions
- **When** a caller invokes `engine.diagnose()` with `SampleSetPlan(split="validation", source_refs=(f"search:{run_id}:{candidate_id}",), policy=policy)`
- **Then** diagnostics read only version-matching sealed records and never auto-relabel, retrain, or re-evaluate.

### Requirement: Signal-appropriate uncertainty diagnostics
`LOW_MARGIN` diagnostics SHALL require complete, comparable class probabilities; when only scalar confidence is available, `LOW_CONFIDENCE` SHALL be used instead.

#### Scenario: Confidence-only prediction records
- **Given** prediction records carrying confidence scores without complete comparable class probabilities
- **When** dataset diagnostics run
- **Then** the diagnostic policy uses `LOW_CONFIDENCE` signals and does not fabricate margin scores.

### Requirement: Non-destructive review and snapshot versioning
`SUSPECTED_LABEL` findings SHALL remain advisory review recommendations and MUST NOT automatically alter gold labels. `apply_reviews` and `add_samples` MUST produce new dataset snapshots while preserving prior revisions.

#### Scenario: Applying human review decisions
- **Given** a diagnostic report containing `SUSPECTED_LABEL` items
- **When** a caller submits human rulings via `apply_reviews`
- **Then** a new versioned dataset snapshot is recorded and historical snapshots remain unchanged.
