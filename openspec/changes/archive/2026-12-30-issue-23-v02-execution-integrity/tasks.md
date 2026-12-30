## 1. Contract and reproducers

Checkpoint `58f3bc5`: 501 engine tests passed, Ruff clean, mypy clean (40 files), eight import contracts passed. The checkboxes below record covered behavior, not release approval. Each audit gap at the end requires separate regression evidence.

- [x] 1.1 Review the five deltas, seven-module mapping and ADR-0003 inventories against `24971855`; validate this change with `--strict`.
- [x] 1.2 Set up counted in-memory storage, synthetic scripted transports, real controls and bounded thread barriers (`test_plan_preparation.py`, `test_classification_parity.py`, `test_offline_cancellation.py`). Never use real credentials, samples or raw logs.
- [x] 1.3 Confirm group-level failing observations and passing reruns. Red → green regression batches: cancellation 24; storage 6 + wire 5; gateway 25 and 26; classification 9; baseline 28; Plan 34; redelivery 9 + 13 + 11; GEPA 17 + interruption 8 + attribution 8; Griffe 5. These are separate runs, not a unique test total. New finish-proof cases remain under 9.9.

## 2. Offline cancellation and publication

- [x] 2.1 Parameterize `test_offline_cancellation.py` over compare, diagnose, apply_reviews and add_samples at entry, put and CAS barriers; verify revisions, cancellation return values, single binding and uncertain confirmation (INV-004, INV-005).
- [x] 2.2 Carry the actual control from the engine Plan to both offline workflow modules, adjudicate before CAS and clean up success, cancellation and failure. Run runtime and commit-recovery tests with original identities.

## 3. Persistence and observability

- [x] 3.1 Test each ADR-0003 ID at top level, nested, on decode and via `extra_types`; test legitimate settings, attempts, Usage and statistics, v1 rejection and unrelated wire drift in `test_storage_codec.py` and `test_wire_admission.py` (INV-003, INV-015).
- [x] 3.2 Complete the single authorized migration generation (`015d3fe`): exactly the five ADR-0003 removals (119 → 114 IDs), seven compatible `_RunMetadata` fields and `AttemptRecord.response_model` added. Verify normal generation is stable and rejects unapproved breaks.
- [x] 3.3 Test synthetic header, URL, prompt, response and exception markers in `test_model_gateway.py`, `test_runtime_gateway.py` and persisted failures in `test_baseline_reuse.py` (INV-012, INV-015). Restrict both trace directions and failure summaries; prove debug bodies remain opt-in only.

## 4. Model binding, classification and metering

- [x] 4.1 Test actual Chat, Responses and Azure requests on static/dynamic routes, strict schemas, invalid settings, overrides, shared-endpoint role mismatch, ID conflicts and behavior fingerprints (INV-007, INV-015). Share parameter normalization and capability checks.
- [x] 4.2 Persist resolvable task, reflection and supplied replay profile IDs, digests and safe snapshots. Verify newly written bindings in a fresh process with `test_execution_bindings.py` and program-asset and persisted tests (INV-010, INV-012). See 9.4 for original v2 reads.
- [x] 4.3 Compare direct and managed evaluations, fresh seed, offline replay and reuse on numeric/missing labels, malformed JSON, confidence and transport errors. Share the classification path; test explicit gold-free inputs, denominator, signals and zero offline LM binding (INV-002, INV-007, INV-008).
- [x] 4.4 Test two concurrent candidates with overlapping sample IDs, 429→success, response model alias, failed usage and zero HTTP before send. Bind worker scopes, deduplicate attempts and reconcile trace, report and cumulative counts (INV-005, INV-012, INV-014).

## 5. Immutable assets and trustworthy evidence

- [x] 5.1 Reproduce `prog:future:1`, `spec:future:1`, evidence-key and dataset-version collisions. Reject known conflicts before reservation and recheck at seal. Verify original assets remain restorable (INV-004, INV-010).
- [x] 5.2 Publish full validation references and per-candidate digests with search CAS. Test interrupted staging, concurrent candidate alignment and probe exclusion in persisted and capture suites (INV-005, INV-013).
- [x] 5.3 Share per-source history, partition, record and offline score verification. Test ambiguous refs, conflicting digests, equal-score substitutions, wrong model, sparse objectives and actual test/replay exclusion from baselines. Retain legitimate multi-source diagnostics and family deduplication (INV-001, INV-008, INV-009, INV-013).
- [x] 5.4 Verify training membership, normalized duplicates, group and gold isolation and immutable versions for reviews/additions in data and sample-set tests (INV-002, INV-009).

## 6. Frozen preparation and idempotency

- [x] 6.1 Share read-only preparation for all seven actions. Test blank IDs, replay coverage and duplicates, GEPA batch and test presence, comparison splits, duplicate samples and commit IDs; assert invalid Plans, zero puts, reserves, commits and requests (INV-001, INV-004, INV-012).
- [x] 6.2 Deep-snapshot predictions, samples, policies and configuration. Mutate originals before and after reservation; verify actual outputs and keys match the inspected Plan (INV-002, INV-008, INV-012).
- [x] 6.3 Freeze auto/explicit/disabled reuse outcomes; test warnings, one-shot read failures and proof drift, ensuring execution never reselects or silently recomputes (INV-008, INV-013).
- [x] 6.4 Include original revision, effective role IDs and digests, request configuration and proof binding in idempotency checks. Test concurrent and delayed redelivery, equal-behavior different IDs, stale workers and lost confirmations without duplicate billing (INV-004, INV-012).

## 7. Hard scoring budget

- [x] 7.1 Replace overshoot expectations in `test_gepa_search.py` and `test_search_capture.py` with independent dispatch counts, exact fits, short remainder, merge probes, concurrent batches, cancellation and error precedence. Cover ten reused rows, budget six, two scores and seed only (INV-005, INV-007, INV-013, INV-014).
- [x] 7.2 Gate every new scoring batch before dispatch on both seed paths while preserving the official loop and selection. Test no fallback, partial candidate or test leakage, unchanged feedback filtering and DSPy isolation (INV-001, INV-006, INV-014).
- [x] 7.3 Reconcile statistics, snapshots, discovery and events for completed batches and denied validation. Verify fresh/reused seed, exploration capacity and all-candidate post-test estimates with three candidates in run mode (INV-001, INV-005, INV-013). See 9.1–9.2 for interrupted accounting and stop precedence.

## 8. Gates, audit and archive

- [x] 8.1 Narrow DSPy internals at the gateway boundary and pass `mypy src` without global ignores or new dependencies. Test exact Griffe inventory, extra/substituted break, same-version removal and tool failure in `tools/harness/tests/test_harness.py`; restore unapproved breaks (INV-011).
- [x] 8.2 Register private helpers in their owning modules, align LikeC4 and invariant test mappings, regenerate normally and inspect API/wire/index diffs (INV-003, INV-011). Migration checkpoint `015d3fe` / `fe33184`: ordinary generation stable, both baseline checks and docs site verification passed. Repeat final gates after remaining fixes under 8.3.
- [x] 8.3 Run the complete design verification block: Ruff, mypy, engine and harness pytest, import contracts, packaging, LikeC4, strict OpenSpec, harness validate/generate/check and both `--base-ref` checks.
- [x] 8.4 Obtain an independent audit against the deltas, INV-001 through INV-015 and both baselines. Append and resolve any gaps; require zero outstanding in-scope P0/P1 findings.
- [x] 8.5 Only after convergence and clean harness checks, sync the five baseline specs and archive this change. Repeat strict all-spec validation, engine checks and harness `check` including both refs.

Pre-archive checkpoint `66591ef`: independent review closed all 17 audit gaps with no outstanding in-scope P0/P1 findings. Engine 633 passed; harness 44 passed; 213 registered test nodes verified. Ruff, mypy (40 files), all eight import contracts, packaging, LikeC4 and docs build/check passed. Harness validation, byte-stable normal generation and checks against the current tree, `24971855` and `0f45c503` passed. Strict OpenSpec validation passed for five specs and the active change.

Post-archive verification (2026-12-30): the five baselines match the original requirements plus the deltas (10 added, 6 modified, none removed). Strict OpenSpec validation passed 5/5 for both `--all` and `--specs`. Engine 633 passed; harness 44 passed. Ruff, mypy (40 files), import contracts (8/8), direct wheel and sdist-to-wheel verification (9 tests each), LikeC4 (4 files), harness `validate`, default `check` and both `--base-ref` checks (`24971855`, `0f45c503`) passed.

## Audit Gap Tasks

Rechecks at `cd2bc38`: gateway 119 tests plus six historical-task cases; budget/cancellation 136 tests plus 23 independent cases; evidence 177 tests. These overlapping suites do not close 9.9 or replace the final gates.

- [x] 9.1 Separate whole-batch capacity reservations from actual new sample scores. In `test_gepa_budget_interruption.py`, cancel after admission but before dispatch (zero new scores), then interrupt validation after a known number of scored rows. Compare progress, budget events and terminal counts to independent scoring observations, not admitted size or completed batches alone. Preserve the cap and exclude late work and partial candidates (INV-005, INV-013, INV-014).
- [x] 9.2 In `test_gepa_budget_interruption.py`, deny a full validation batch while budget remains and make the stop condition return true on the resulting snapshot. Once `blocked` is latched, require `BUDGET`, not `CONDITION`, in statistics and stop events; preserve cancellation and fatal-error precedence (INV-005, INV-013).
- [x] 9.3 Close an already-bound `ExecutionControl` on rejection before reservation. Exercise proof drift and conflicting request or asset keys in `test_execution_bindings.py`; keep the original exception, reject rebinding and require `request_cancel()` to return false after rejection, with no writes or model calls (INV-004, INV-005, INV-012).
- [x] 9.4 Reopen legitimate original Schema v2 Programs from frozen `24971855` payloads with `adapter_strategy="json"`, `reasoning_effort="none"`, scalar `stop` and integer penalties. Verify the original declaration and digest before normalizing effective behavior; preserve historical bindings, reject mismatched digests and forbidden settings, and require current fingerprints for new evidence (INV-003, INV-008, INV-010, INV-015).
- [x] 9.5 Verify successful baseline and diagnostic sources against the original `finish:<run_id>` commit and their historical task and, where applicable, reflection profile IDs, digests and snapshots. Test missing or mismatched finish proof and corruption of either role. Preserve legitimate diagnostics from a sealed partial search after post-test failure without making that partial result eligible for reuse (INV-004, INV-009, INV-010, INV-013).
- [x] 9.6 Pin the storage identity used to prepare each Plan. Create two stores with the same task ID and revision but different content, replace `engine.storage` after planning and verify that no old Plan reads, writes or runs against the replacement. Cover all seven actions, including offline publication (INV-004, INV-012).
- [x] 9.7 Validate local replay candidate provenance even with an explicit `model_profile`. Test a local non-search run, absent or ambiguous candidate and mismatched Program/Spec lineage. Reject before any put or reservation, while preserving valid local and supported external replay with zero LM calls (INV-004, INV-008, INV-010).
- [x] 9.8 Reject the same profile ID bound to different model definitions across task snapshots and the model registry in both `tasks.create` and `programs.create`. Count storage calls to prove rejection precedes the first object put and CAS; retain identical bindings and verify the original assets are unchanged (INV-004, INV-010, INV-015).
- [x] 9.9 On successful redelivery, read the result and all associated details from the original `finish:<run_id>` revision. Redirect latest result, report and prediction references after success for evaluate, replay, search and run; require original summaries and rows without new writes or model calls. Reject missing proof, forged success after an invalid predecessor, and a finish lookup pointing to the wrong revision rather than trusting current aliases (INV-004, INV-008, INV-012, INV-013).
  Independent rerun at `53eca5e`: 178 tests passed. Forged finishes and misdirected revisions were rejected; genuine redelivery made zero writes and zero model calls.

### Gateway dispatch, routing and classification

- [x] 9.10 Cancel from the credential callback or while it is blocked, then let it return a valid synthetic credential. In `test_model_gateway.py`, require cancellation before transport, no HTTP attempt or exchange for the cancelled send, and no retry after cancellation (INV-005, INV-012).
- [x] 9.11 Revalidate the dynamic gateway protocol and route for each effective role before reservation. In `test_plan_preparation.py`, change the resolver between planning and execution and reject drift before writes or HTTP; change it again after reservation and verify every send and retry uses the validated execution binding, without persisting credentials (INV-004, INV-012, INV-015).
- [x] 9.12 Reject call-level predictor `n` and `cache` overrides before DSPy can consume them or serve cached output. Test prohibited `predictor.config` settings at task creation, requiring rejection before the first object put or CAS as well as zero HTTP requests (`test_classification_parity.py`, `test_plan_preparation.py`, INV-007, INV-012, INV-015).
- [x] 9.13 Script HTTP 200 Responses envelopes with non-success statuses such as `failed` and `incomplete`. Verify a provider failure aborts evaluation instead of becoming an invalid classification row, even with plausible output text. Retain invalid-output scoring for malformed classification content in a completed response (`test_model_gateway.py`, `test_classification_parity.py`, INV-007, INV-008).
- [x] 9.14 Prevent a query or fragment in `base_url` from swallowing the appended operation or Azure deployment path. In `test_model_gateway.py`, cover both delimiters and require rejection before send for unsupported URLs; verify accepted routes on the actual transport, including optional `api-version` (INV-007, INV-015).

### Candidate and response attribution

- [x] 9.15 In `test_search_capture.py` and `test_gepa_budget_interruption.py`, exercise concurrent official GEPA child validation on both fresh and reused seed paths. Match worker sample scopes, attempts, traces and captured records to the adopted child ID, not `None` or the parent. Keep trial minibatches and merge probes distinct from official validation (INV-012, INV-013, INV-014).
- [x] 9.16 Derive `response_model` only from safe model metadata actually returned by the provider. In `test_model_gateway.py` and `test_runtime_gateway.py`, omit the model on success and include an alias on an error response; require `None` and that alias respectively in attempts and traces. Preserve the requested model and stable request identity across retries (INV-012, INV-015).

### External value-type compatibility

- [x] 9.17 Restore explicit `extra_types` support for a safe external dataclass implementing the public `Scorer` protocol. Do not reject its own legitimate v2 wire ID solely because a base class in its MRO belongs to `sprint.engine`. Test round-trip and historical payload reads via `Codec(extra_types=...)` and `Task.load(..., extra_types=...)`; reject unregistered types, runtime-only types and their subclasses, and impersonation of reserved IDs (`test_storage_codec.py`, `test_storage_queries.py`, INV-003, INV-010, INV-015).
  Independent verification at `62399bb`: an external Scorer payload produced by `24971855` round-tripped byte for byte. All 20 runtime-derived cases and 123 reserved-ID impersonation cases were rejected.
