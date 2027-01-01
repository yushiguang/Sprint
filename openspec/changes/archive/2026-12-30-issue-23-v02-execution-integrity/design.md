## Context and decisions

Audit point: `24971855`, original master parent `0f45c503`. [ADR-0003](../../../../architecture/adr/0003-v02-execution-integrity.md) defines the only wire correction, API inventory and revised GEPA integration. Keep ADR-0002's synchronous Plans, pinned Task reads, immutable assets, built-in gateway and CAS. The five baseline capability names in `specs/` cover seven implementation modules; do not create duplicate domain specs.

## Blast radius

From `architecture/generated/agent-index.json`, `architecture/registry/modules.yaml` and LikeC4 `engine_domains` / `flow_*` at the audit point. Each LikeC4 ID is `sprint_engine.<module_id>`. File stems below are relative to `packages/engine/src/sprint/engine/`; primary test stems are `packages/engine/tests/{unit,contracts,workflows}/test_<stem>.py`. INV suffixes refer to `architecture/registry/invariants.yaml`.

| module_id / layer | allowed_dependencies | Affected files / integration boundaries | primary_tests | INV |
| --- | --- | --- | --- | --- |
| storage / foundation | none | `_contracts`, `_persistence`, `results`, `tasks`, `storage` | unit: storage, storage_codec, storage_queries | 003,004,007,008,010,011,015 |
| runtime / runtime | storage | `_runtime`, `gateway`, `_lm15_gateway`, `events` | unit: runtime, runtime_gateway, model_gateway | 005,007,011,012,014 |
| core / domain | storage | `program`, `assets`, `data`, `quality` | unit: program, program_assets, program_data, quality | 001,002,007,009,010,011,015 |
| evaluation / domain | storage, core, runtime | `_evaluation`, `scoring`, `metrics` | unit: evaluation_scoring, evaluation_metrics, evaluation_dataset; contracts: reference | 002,005,007,008,011,014 |
| diagnostics / domain | storage, core, evaluation | `evidence`, `diagnostics`, `sample_sets` | unit: diagnostics, diagnostic_sample_sets, search_diagnostics | 002,009,011,013 |
| optimization / integration | storage, core, evaluation | `_integrations/{gepa,callbacks,capture,reflection}`, `feedback` | contracts: gepa_search, gepa_reflection_feedback, search_capture | 001,005,006,007,011,013,014 |
| engine / workflow | storage, runtime, core, evaluation, diagnostics, optimization | `_engine`, `_managed`, `plans`, `workflows/{evaluation,samples,optimization,validation,baseline_reuse}` | workflows: acceptance, baseline_reuse, managed, persisted | 001,004,005,010,011,012,013 |

Allow focused new **private helpers in the owning module**: storage admission literals and pure model option normalization; runtime transport typing, trace filtering and attempt scopes; core adapter/schema or asset checks; evaluation normalization and offline record verification; diagnostics source alignment; optimization run-local batch admission and upstream integration under `_integrations/`; engine request snapshots, preflight, asset/evidence checks and commit control under the engine root or `workflows/`. Names are internal. Engine orchestrates shared lower-layer functions; pass execution hooks through existing interfaces, not an `optimization → runtime` import. The harness may read literal tables via AST and isolate Griffe parsing under `tools/harness/` (`wire_guard.py`, `checks.py`, CLI integration and tests). No reverse engine-to-harness dependency.

Register each new source exactly once and align LikeC4 components and invariant tests before generating; no new layers, dependency edges, import exceptions or cycles ([#11](https://github.com/yushiguang/Sprint/issues/11)). Extract rather than enlarging >1,000-line files ([#12](https://github.com/yushiguang/Sprint/issues/12)). No private helper export, automatic serialization of new dataclasses, dependency changes or global mypy ignores. Limit DSPy transport internals to the gateway adapter, preferring public interfaces and narrow types. Sync relevant registry, derived views and current contract documentation only; never edit historical archives or generated files by hand.

## Execution boundaries

1. **Publication.** The offline Plan closures currently probe `control.cancelled` and omit the control downstream. Use the real single-use lifecycle and `request_cancel()` semantics, entry/staging checkpoints and `prepare_success()` immediately before root CAS. Finish or fail on every exit. Unreachable staged objects are not publication; pre-cancel means not even an object write. Propagate uncertain commits with their original identity.
2. **Storage and observability.** Replace broad module/AST discovery with a shared explicit value-type table. Check nested values, decoder resolution and extension identities before construction. Keep validated value settings and statistics, not host bindings or full exchanges. Apply allowlists to both header directions and URL components. Store only safe error codes and controlled IDs; never copy request bodies or exception text into events or failures.
3. **Model and classification.** Separate display identity from canonical behavior. Validate both roles independently against effective protocol capabilities and reject conflicting definitions or overrides. Pin resolvable non-secret role snapshots including supplied replay metadata. Share classification adapter and isolated per-thread context across fresh search and direct/managed online evaluation. Replay and evidence verification consume normalized data offline. Attribute attempts inside each candidate/sample worker, restore scope on exit and aggregate retries by stable request ID, not returned model.
4. **Sealing and proof.** Reject predictable asset-key collisions before reserve and recheck every new key at seal. Publish captured validation references and per-candidate canonical digests with the search. Resolve each source's historical run, candidate, immutable rule/model bundle, actual partition and version. Check all available digest copies against recomputation, exact row structure, unique IDs, gold, per-target and row scores, mean and sparse objectives. No `digest_a or digest_b` shortcut. Distinguish stricter successful validation-only reuse from existing legitimate explicit multi-source diagnostics and family deduplication.
5. **Preparation and replay.** Prepare validated snapshots once; copying an outer tuple is insufficient. Snapshot user data and policy/configuration, not runtime handles, clients or credentials. `auto` can skip unverified records with warnings only while planning; explicit fails closed and `None` never reuses. Freeze even the no-match outcome. For a new execution verify the selected proof and revision before any reserve. Check already committed redelivery against its original frozen request first, not the current dataset or newest evidence. Include effective role IDs **and** digests, original revision, normalized inputs/config and source binding in request identity. Preserve single-writer CAS, stale worker fencing and `resolve_commit`.
6. **Budget.** Follow ADR-0003 §3 on both seed paths. The upstream stopper alone runs too late, and returning an empty merge proposal can fall through to reflection. Gate each whole batch atomically before worker submission, latch a denied dispatch and stop through the official loop without masking cancellation/errors. Capture only complete official validations. For `V>0`, `S=0` on reuse or `V` otherwise, exploration capacity `B−S`, and `T` test rows (`0` in search mode), a safe full-validation candidate bound is `1 + floor((B−S)/V)`. Post-test cost is `N × T` for the actual candidate count `N`; never add seed twice or interpret a sample estimate as an HTTP ceiling.

## Invariant checklist and reproduction

Use synthetic fixtures only. Instrument `MemoryTaskStorage` after setup to count object puts, root CAS, reservations and visible revisions. Script transports and deterministic optimizer responses; assert actual dispatches independently of reported counters. Use fresh `ExecutionControl` objects and bounded thread barriers, not sleeps. For each defect run the named suite with the new case against unfixed behavior first; retain the failing observation, then rerun after its fix. Existing registry node IDs remain required or must map to equivalent stricter renamed tests.

| Invariant | Verification and distinguishing assertion |
| --- | --- |
| INV-001 | `test_acceptance.py`, `test_gepa_search.py`: unique test marker absent from search, reflection and seed evidence; missing test for run rejected before reserve. |
| INV-002 | `test_program_data.py`, `test_diagnostic_sample_sets.py`: reject normalized duplicates, group overlap and gold in `with_inputs`; inspect actual requests. |
| INV-003 | `test_storage_codec.py`, `test_harness.py`, `harness:wire-types-v1`: exactly the five ADR removals, v1 still rejected; unrelated drift fails. |
| INV-004 | `test_storage.py`, `test_persisted.py`: collide with `prog:future:1` and `spec:future:1` independently; lose CAS confirmation and reconcile without replacing history. |
| INV-005 | `test_runtime.py`, `test_managed.py`, `test_search_capture.py`: cancel each offline action before entry, blocked in put, then inside CAS; expect no puts, no publication, then false respectively. Fence late worker results. |
| INV-006 | `test_gepa_reflection_feedback.py`: inspect reflection input for nested confidence/custom-score leakage and unchanged original records on both seed paths. |
| INV-007 | `test_program.py`, `test_evaluation_dataset.py`: numeric vs string label, missing field, malformed JSON and literal `"invalid"`; true transport/program failures propagate. |
| INV-008 | `test_reference.py`, `test_evaluation_metrics.py`, `test_baseline_reuse.py`: identical row/aggregate scores, digest, sparse objectives and diagnostic signals offline with zero LM binds. |
| INV-009 | `test_diagnostics.py`, `test_search_diagnostics.py`: exchange equal-score predictions, conflict one digest or candidate, reject non-member reviews; keep valid multi-source votes. |
| INV-010 | `test_program_assets.py`, `test_persisted.py`: reopen from another process, verify original rules, demos and model bindings including reflection and replay. |
| INV-011 | `test_harness.py`, `import-linter`, `griffe:api-snapshot`, `packaging-verify`: exact migration only; added or substituted finding, same-version removal or failed tool fails. Preserve typed PEP 420 package. |
| INV-012 | `test_managed.py`, `test_runtime_gateway.py`: race same ID at reserve, retry after success and transient read failure, vary equal-behavior profile IDs; 429 then success is one logical request with two attempts. |
| INV-013 | `test_gepa_search.py`, `test_search_capture.py`: reuse ten rows with budgets 6/12 and improving one-row parent/child; expect 2/12 new scores, only seed vs complete child, probes excluded. |
| INV-014 | `test_runtime.py`, `test_runtime_gateway.py`, `test_acceptance.py`: overlap two candidates and workers; verify sample, trace, DSPy settings, history and report isolation. |
| INV-015 | `test_storage_codec.py`, `test_model_gateway.py`: inject synthetic markers into both header directions, URL and exception; inspect persisted bytes/events, trace and forged nested envelopes including `extra_types`. |

## Verification and rollout

Run from the repository root. Before migration compare the wire diff with ADR-0003; **only once**, after exact review, run `uv run --directory packages/engine python ../../tools/harness/cli.py generate --allow-breaking-wire-change`. Then run normal gates below. Confirm the original PR's actual master base SHA at verification (`0f45c503` at audit); use that SHA if it moved. Review the generated diff and repeat generation for determinism.

```sh
export OPENSPEC_TELEMETRY=0
npx --yes @fission-ai/openspec@latest validate issue-23-v02-execution-integrity --strict
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine pytest ../../tools/harness/tests -v
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
npm --prefix apps/docs run likec4:validate
uv run --directory packages/engine python ../../tools/harness/cli.py validate
uv run --directory packages/engine python ../../tools/harness/cli.py generate
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine python ../../tools/harness/cli.py check --base-ref 24971855
uv run --directory packages/engine python ../../tools/harness/cli.py check --base-ref 0f45c503
npx --yes @fission-ai/openspec@latest validate --all --strict
```

Independently audit the complete repair against both diffs, deltas and invariants. Track and resolve gaps before syncing baseline specs and archiving. Re-run strict validation and harness checks after sync. Never roll back by allowing runtime secrets to decode.
