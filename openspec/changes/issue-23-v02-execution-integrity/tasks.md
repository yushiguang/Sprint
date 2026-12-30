## 1. Contract and reproducers

- [x] 1.1 Review the five deltas, seven-module mapping and ADR-0003 inventories against `24971855`; validate this change with `--strict`.
- [ ] 1.2 Set up counted in-memory storage, synthetic scripted transports, real controls and bounded thread barriers. For each group below demonstrate the regression on unfixed behavior before its fix, then rerun the same cases. Never use real credentials, samples or raw logs.

## 2. Offline cancellation and publication

- [ ] 2.1 Parameterize `test_managed.py` / `test_persisted.py` over compare, diagnose, apply_reviews and add_samples at entry, put and CAS barriers; verify revisions, cancellation return values, single binding and uncertain confirmation (INV-004, INV-005).
- [ ] 2.2 Carry the actual control from the engine Plan to both offline workflow modules, adjudicate before CAS and clean up success, cancellation and failure. Run runtime and commit-recovery tests with original identities.

## 3. Persistence and observability

- [ ] 3.1 Test each ADR-0003 ID at top level, nested, on decode and via `extra_types`; test legitimate settings, attempts, Usage and statistics, v1 rejection and unrelated wire drift in codec and harness suites (INV-003, INV-015).
- [ ] 3.2 Share one explicit allowlist between storage and `wire_guard.py`; compare projected removals with ADR-0003 before the single authorized migration generation. Verify normal generation refuses unapproved breaks.
- [ ] 3.3 Test synthetic header, URL, prompt, response and exception markers in `test_model_gateway.py`, `test_runtime_gateway.py` and persisted failures (INV-012, INV-015). Restrict both trace directions and failure summaries; prove debug bodies remain opt-in only.

## 4. Model binding, classification and metering

- [ ] 4.1 Test actual Chat, Responses and Azure requests on static/dynamic routes, strict schemas, invalid settings, overrides, shared-endpoint role mismatch, ID conflicts and behavior fingerprints (INV-007, INV-015). Share parameter normalization and capability checks.
- [ ] 4.2 Persist resolvable task, reflection and supplied replay profile IDs, digests and safe snapshots. Verify restored rule and model bindings in a fresh process with program-asset and persisted tests (INV-010, INV-012).
- [ ] 4.3 Compare direct and managed evaluations, fresh seed, offline replay and reuse on numeric/missing labels, malformed JSON, confidence and transport errors. Share the classification path; test explicit gold-free inputs, denominator, signals and zero offline LM binding (INV-002, INV-007, INV-008).
- [ ] 4.4 Test two concurrent candidates with overlapping sample IDs, 429→success, response model alias, failed usage and zero HTTP before send. Bind worker scopes, deduplicate attempts and reconcile trace, report and cumulative counts (INV-005, INV-012, INV-014).

## 5. Immutable assets and trustworthy evidence

- [ ] 5.1 Reproduce `prog:future:1`, `spec:future:1`, evidence-key and dataset-version collisions. Reject known conflicts before reservation and recheck at seal. Verify original assets remain restorable (INV-004, INV-010).
- [ ] 5.2 Publish full validation references and per-candidate digests with search CAS. Test interrupted staging, concurrent candidate alignment and probe exclusion in persisted and capture suites (INV-005, INV-013).
- [ ] 5.3 Share per-source history, partition, record and offline score verification. Test ambiguous refs, conflicting digests, equal-score substitutions, wrong model, sparse objectives and actual test/replay exclusion from baselines. Retain legitimate multi-source diagnostics and family deduplication (INV-001, INV-008, INV-009, INV-013).
- [ ] 5.4 Verify training membership, normalized duplicates, group and gold isolation and immutable versions for reviews/additions in data and sample-set tests (INV-002, INV-009).

## 6. Frozen preparation and idempotency

- [ ] 6.1 Share read-only preparation for all seven actions. Test blank IDs, replay coverage and duplicates, GEPA batch and test presence, comparison splits, duplicate samples and commit IDs; assert invalid Plans, zero puts, reserves, commits and requests (INV-001, INV-004, INV-012).
- [ ] 6.2 Deep-snapshot predictions, samples, policies and configuration. Mutate originals before and after reservation; verify actual outputs and keys match the inspected Plan (INV-002, INV-008, INV-012).
- [ ] 6.3 Freeze auto/explicit/disabled reuse outcomes; test warnings, one-shot read failures and proof drift, ensuring execution never reselects or silently recomputes (INV-008, INV-013).
- [ ] 6.4 Include original revision, effective role IDs and digests, request configuration and proof binding in idempotency checks. Test concurrent and delayed redelivery, equal-behavior different IDs, stale workers and lost confirmations without duplicate billing (INV-004, INV-012).

## 7. Hard scoring budget

- [ ] 7.1 Replace overshoot expectations in `test_gepa_search.py` and `test_search_capture.py` with independent dispatch counts, exact fits, short remainder, merge probes, concurrent batches, cancellation and error precedence. Cover ten reused rows, budget six, two scores and seed only (INV-005, INV-007, INV-013, INV-014).
- [ ] 7.2 Gate every new scoring batch before dispatch on both seed paths while preserving the official loop and selection. Test no fallback, partial candidate or test leakage, unchanged feedback filtering and DSPy isolation (INV-001, INV-006, INV-014).
- [ ] 7.3 Reconcile statistics, snapshots, discovery and events against actual work. Verify fresh/reused seed, exploration capacity and all-candidate post-test estimates with three candidates in run mode (INV-001, INV-005, INV-013).

## 8. Gates, audit and archive

- [ ] 8.1 Narrow DSPy internals at the gateway boundary and pass `mypy src` without global ignores or new dependencies. Test exact Griffe inventory, extra/substituted break, same-version removal and tool failure in `tools/harness/tests/test_harness.py`; restore unapproved breaks (INV-011).
- [ ] 8.2 Register any private helpers in their owning modules, align LikeC4 and invariant test mappings, regenerate normally and inspect API/wire/index diffs (INV-003, INV-011).
- [ ] 8.3 Run the complete design verification block: Ruff, mypy, engine and harness pytest, import contracts, packaging, LikeC4, strict OpenSpec, harness validate/generate/check and both `--base-ref` checks.
- [ ] 8.4 Obtain an independent audit against the deltas, INV-001 through INV-015 and both baselines. Append and resolve any gaps; require zero outstanding in-scope P0/P1 findings.
- [ ] 8.5 Only after convergence and clean harness checks, sync the five baseline specs and archive this change. Repeat strict all-spec validation, engine checks and harness `check` including both refs.
