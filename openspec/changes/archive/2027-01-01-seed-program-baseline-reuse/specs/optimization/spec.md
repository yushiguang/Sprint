# Spec Delta: optimization

## MODIFIED Requirements

### Requirement: Automatic and explicit baseline validation reuse (Scope I)
`task.optimize` SHALL reuse only verified validation evidence from successful `evaluate` or captured `search:<run_id>:<cid>` runs. Seed `"0"` MUST match historical Program (`prog:<run_id>:<cid>`, or `run.program_id` strictly when `cid == "0"`), Spec, `model_id`, current `model_fingerprint`, dataset version, validation split, and candidate (`tests/workflows/test_baseline_reuse.py`, INV-001, INV-008, INV-010, INV-012, INV-013). Uncaptured search runs SHALL be skipped silently in `auto` mode.

#### Scenario: Auto-matching a prior independent validation evaluation
- **Given** valid validation evidence and a newer corrupt source at the pinned revision
- **When** planning in `auto` mode
- **Then** the planner scans newest first, warns about the skipped corrupt source, selects the newest verified match and pins its reference, digest and offline score, or records a fresh decision if none qualifies.

#### Scenario: Auto-matching captured validation records from a prior optimization
- **Given** a verified captured candidate with inherited instructions and demos
- **When** planning continuation from its Program (`prog:<run_id>:<cid>`) and executing with unchanged evidence
- **Then** `search:<run_id>:<cid>` supplies complete seed outputs, scores and sparse objectives with no seed model calls, preserving the candidate's rules and historical identity.

#### Scenario: Reusing a prior search baseline from the original seed program_id
- **Given** a bound seed `Program` (`prog-<seed>`) that completed a successful `optimize(mode="search" | "run")` with `capture_search_predictions=True` as `<prev_run_id>`
- **When** planning a subsequent `task.optimize(prog-<seed>, ...)` in `auto` mode or with explicit `baseline_evaluation="search:<prev_run_id>:0"` under unchanged dataset version, `model_id`, `inference`, and `model_fingerprint`
- **Then** `plan.ok` is `True`, `plan.baseline_reuse.reused` is `True`, `plan.baseline_reuse.source_kind == "search"`, `plan.baseline_reuse.source_ref == "search:<prev_run_id>:0"`, `plan.budget.seed_val_calls == 0`, and execution performs zero seed validation task-LM calls.

#### Scenario: Rejecting non-baseline candidates or drifted spec, inference, or model_fingerprint for original seed
- **Given** a successful captured search `<prev_run_id>` started from `prog-<seed>` that accepted candidate `"1"` (`prog:<prev_run_id>:1`)
- **When** a caller requests `baseline_evaluation="search:<prev_run_id>:1"` with `prog-<seed>`, OR changes `spec`, `inference`, or gateway `ModelCapabilities` (`revision` / `supports_response_schema`) and plans with `auto` or explicit `search:<prev_run_id>:0`
- **Then** non-baseline explicit reuse fails closed with a `program_id` mismatch, changed `spec` or `inference` fails closed without cross-Program reuse, and changed `model_fingerprint` skips with `model_fingerprint_mismatch` in `auto` mode and fails closed in explicit mode.

#### Scenario: Silently skipping uncaptured prior searches in auto mode
- **Given** a successful search `<uncaptured_run_id>` started from `prog-<seed>` with `RuntimeConfig(capture_search_predictions=False)` and no other validation evidence
- **When** planning `task.optimize(prog-<seed>, baseline_evaluation="auto")`
- **Then** `plan.baseline_reuse.reused` is `False`, `plan.baseline_reuse.reason == "no_matching_validation"`, and `plan.warnings` contains no `verification_failed` warning for `<uncaptured_run_id>`; if an older captured search or evaluation exists, `auto` selects that older verified source cleanly.

#### Scenario: Rejecting mismatched explicit baseline reference or changed ModelProfile
- **Given** an ambiguous reference, mismatched `InferenceSpec` or `ModelCapabilities` (`revision` or `supports_response_schema`), failed source, or test report presented as validation
- **When** requesting that reference explicitly
- **Then** the Plan is invalid rather than falling back; `None` independently forces a fresh seed even when a valid source exists.

#### Scenario: A selected source cannot change at execution
- **Given** a valid auto selection and another eligible older source
- **When** the selected source fails a single read or its digest changes on execution
- **Then** execution rejects before reservation and model calls, requires replanning and never silently switches or recomputes. A previously committed identical request instead returns its original result without reselection.
