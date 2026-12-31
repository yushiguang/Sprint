# Spec Delta: optimization

## ADDED Requirements

### Requirement: Reflection isolation from InferenceSpec
During prompt optimization, the reflection LM MUST NOT see, receive, or propose modifications to `InferenceSpec` or `model_id`. All candidate `Program`s produced by a search run MUST inherit the baseline `Program`'s exact `(model_id, inference)` unchanged (`tests/contracts/test_gepa_reflection_feedback.py`, `tests/workflows/test_managed.py`, INV-006, INV-010).

#### Scenario: InferenceSpec excluded from reflection prompts and inherited by candidates
- **Given** an optimization run whose seed `Program` has `model_id="m1"` and `InferenceSpec(temperature=0.35, max_tokens=256, reasoning_effort="low")`
- **When** GEPA constructs reflection inputs and accepts a derived candidate `Program`
- **Then** the reflection `ModelRequest` messages contain zero `InferenceSpec` parameter names/values or `model_id` metadata, and the accepted child `Program` persists the exact same `(model_id, inference)` as the seed `Program`.

## MODIFIED Requirements

### Requirement: Automatic and explicit baseline validation reuse (Scope I)
`task.optimize` SHALL reuse only verified validation evidence from successful `evaluate` or captured `search:<run_id>:<cid>` runs. Seed `"0"` MUST match historical Program, Spec, `model_id`, current `model_fingerprint` (hashing `model_id`, `revision`, `supports_response_schema`, and `InferenceSpec`), dataset version, validation split, and candidate (`tests/workflows/test_baseline_reuse.py`, INV-001, INV-008, INV-010, INV-012, INV-013).

#### Scenario: Auto-matching a prior independent validation evaluation
- **Given** valid validation evidence and a newer corrupt source at the pinned revision
- **When** planning in `auto` mode
- **Then** the planner scans newest first, warns about the skipped corrupt source, selects the newest verified match and pins its reference, digest and offline score, or records a fresh decision if none qualifies.

#### Scenario: Auto-matching captured validation records from a prior optimization
- **Given** a verified captured candidate with inherited instructions and demos
- **When** planning continuation from its Program and executing with unchanged evidence
- **Then** `search:<run_id>:<cid>` supplies complete seed outputs, scores and sparse objectives with no seed model calls, preserving the candidate's rules and historical identity.

#### Scenario: Rejecting mismatched explicit baseline reference or changed ModelProfile
- **Given** an ambiguous reference, mismatched `InferenceSpec` or `ModelCapabilities` (`revision` or `supports_response_schema`), failed source, or test report presented as validation
- **When** requesting that reference explicitly
- **Then** the Plan is invalid rather than falling back; `None` independently forces a fresh seed even when a valid source exists.

#### Scenario: A selected source cannot change at execution
- **Given** a valid auto selection and another eligible older source
- **When** the selected source fails a single read or its digest changes on execution
- **Then** execution rejects before reservation and model calls, requires replanning and never silently switches or recomputes. A previously committed identical request instead returns its original result without reselection.
