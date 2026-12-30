# ADR-0003: Bound v0.2 persistence, API migration and GEPA scoring

- **Status:** Accepted
- **Date:** 2026-12-30
- **Related:** [Feature #23](https://github.com/yushiguang/Sprint/issues/23), [PR #24](https://github.com/yushiguang/Sprint/pull/24), `issue-23-v02-execution-integrity`
- **Amends:** [ADR-0002](0002-v0-2-domain-model-gateway-and-task-handle.md) §§1–2, 5. Its clean v2 schema, model separation, synchronous Plans, CAS and Scope I remain in force.

## Context

At `24971855`, package-wide dataclass discovery admits host configuration and complete exchanges. `griffe check` against `0f45c503` reports the already planned API migration as a failure. GEPA checks its stopper between iterations: offsetting the reused seed corrects the opening balance but does not prevent a full validation batch from exceeding the remainder. A reported limit of 2 with 6 new scores is not a limit.

## Decision

### 1. One pre-release Schema v2 correction (INV-003, INV-015)

`architecture/generated/wire-types-v1.json` is the historical filename; its `schema_version` is **2**. Of the 119 entries in `wire_types` at `24971855`, remove **only** these five IDs from persistence, not their Python definitions:

| Wire ID | Why it must never be stored or reconstituted |
| --- | --- |
| `sprint.engine.gateway.EndpointConfig` | Resolves physical URLs, API credentials and default headers for one host. |
| `sprint.engine.gateway.GatewayConfig` | Contains endpoint bindings and may carry a resolver or transport. Even a static or empty binding is runtime-only. |
| `sprint.engine._engine.ObserverConfig` | Holds host event handlers and the trace sink. Empty hooks do not turn it into a portable asset. |
| `sprint.engine.gateway.ModelCallExchange` | Observer-only copy of request/response bodies, headers and URL; sanitizing it does not authorize persistence. |
| `sprint.engine._lm15_gateway.InterceptedExchange` | Thread-local HTTP interception buffer, including raw debug bodies before the observer boundary. |

Keep all 114 other IDs. In particular, `_contracts.RuntimeConfig` is a validated value of thread counts and a capture flag, not routing or credentials (`test_storage_codec.py` exercises it). Keep `_contracts.ModelProfile` declarative. `results.RuntimeStatistics`, `gateway.AttemptRecord`, `gateway.ModelStatistics`, `gateway.TokenCount`, search statistics/snapshots and the external `dspy.lm15.Usage` must round-trip without full exchanges. Do not remove existing fields or change tag, prefix, root requirements or enum values. Additive metadata must preserve legitimate v2 reads; missing verification data cannot constitute proof for reuse.

Use one explicit, statically readable admission table for the codec and harness. Require canonical type identity and kind before construction, recursively in both directions. No implicit future helper admission, re-export alias, subclass or `extra_types` override of a forbidden type or reserved ID. Preserve explicitly registered safe external records. Reject old forbidden payloads even if already serialized; no permissive reader, credential migration, v1 aliases or fallback decoder. Hosts must recreate bindings outside storage and treat previously exposed credentials as compromised. Do not echo secrets in errors. Trace is opt-in, memory-only, with both directions' headers and URL fields allowlisted, userinfo and fragments removed; ordinary events and stored failures use controlled metadata only.

Compare the proposed snapshot with `24971855` **before** the one authorized `generate --allow-breaking-wire-change`. Require the above exact removal set and no other breaking differences. Review additive fields separately. Then run ordinary generation and `check` without a bypass, including a negative test for unrelated removal. Never hand-edit the snapshot or make the flag a CI default.

### 2. Exact ADR-0002 migration, not a general minor-version exception (INV-011)

Reproduce at `24971855` from the repository root with `packages/engine/.venv/bin/griffe check --no-color -a 0f45c503 -s packages/engine/src sprint.engine`. Griffe 2.5.0 produced the following 14 `Public object was removed` and 4 `Parameter was removed` findings. Paths below are relative to `packages/engine/src/sprint/engine/`. Authorization derives only from ADR-0002 §§1–5:

| File | Removed object | Replacement / reason |
| --- | --- | --- |
| `__init__.py` | `OptimizationEngine` | `SprintEngine` and task Plans (§§3–4) |
| `__init__.py` | `TaskView` | top-level `Task` (§3) |
| `tasks.py` | `TaskView` | `tasks.Task` (§3), distinct from the re-export |
| `assets.py` | `ProgramDefinition` | `SpecDefinition` (§1) |
| `assets.py` | `ProgramContract` | `SpecContract` (§1) |
| `assets.py` | `ProgramAsset` | rule-only `ClassificationSpec`; `bind_program` binds a model (§1) |
| `assets.py` | `export_program` | `export_spec` (§1) |
| `assets.py` | `export_candidate` | `export_spec_candidate` (§1) |
| `assets.py` | `restore_program` | `restore_spec` (§1) |
| `assets.py` | `asset_to_dict` | `spec_to_dict` (§1) |
| `assets.py` | `serialize_asset` | `serialize_spec` (§1) |
| `assets.py` | `asset_from_dict` | `spec_from_dict` (§1) |
| `assets.py` | `deserialize_asset` | `deserialize_spec` (§1) |
| `assets.py` | `verify_program` | `verify_spec` (§1) |

| File | Callable(parameter) | Replacement / reason |
| --- | --- | --- |
| `workflows/optimization.py` | `optimize(baseline_program_id)` | `program_id` selects the bound baseline (§§1, 5) |
| `workflows/optimization.py` | `optimize(profile)` | task profile from `Program`, separate `reflection_profile` (§§1–2) |
| `workflows/evaluation.py` | `evaluate_program(profile)` | `program_id` resolves the model (§§1–2) |
| `workflows/evaluation.py` | `replay_predictions(profile)` | optional declarative `model_profile`, no online LM (§§1–2) |

Always run Griffe against the requested ref. Only the actual `sprint-engine` **0.1.0 → 0.2.0** comparison can accept this exact inventory. Match diagnostic kind, repository path, symbol and parameter, ignoring line numbers but not multiplicity. Fail closed on other breakage, unknown output, version/ref lookup failure, missing tool or abnormal exit. Never exempt same-version diffs, whitelist by count, match a basename alone, or suppress errors with the migration. Restore compatibility for anything outside ADR-0002.

### 3. Admission before evaluation, not retrospective offsets (INV-001, INV-005, INV-006, INV-007, INV-013, INV-014)

`max_metric_calls = B` is a hard bound on **new sample evaluations during search**, not on model invocations, HTTP attempts, tokens or independent post-search tests. For validation size `V`, charge a fresh seed `V` once; a verified reused seed costs zero. Keep fresh preflight `B > V` and reused preflight `B >= 1`. Offline verification, capture, callback delivery and deriving feedback from already scored rows do not spend additional units.

- Both paths may use one run-local adapter with the pinned `dspy==3.5.1` / `gepa==0.1.4` official `GEPAEngine.run` loop, including direct engine construction or narrow local wrappers where `dspy.GEPA.compile` / `gepa.api.optimize` cannot gate individual batches. Preserve upstream selector, seeded randomness, proposals, merge, strict improvement, full validation, callbacks and result lineage. No forked loop, global patch, third-party edit, serialized optimizer state, new dependency or test input to search.
- Atomically admit **all** required rows before dispatch for each parent minibatch, child minibatch, merge probe and full validation, including concurrent work. If the batch cannot fit, dispatch none, latch normal `BUDGET` termination and keep previous completed state. No smaller fallback, same-iteration reflection after a blocked merge, or partially validated candidate. Propagate cancellation and genuine errors first; a host budget exception is not this internal stop.
- Report actual new work from a single run counter across progress, `budget_updated`, snapshots, discovery counts and final statistics. An upstream seed offset may translate accounting only; never clamp overspend or count a reused seed as a new full evaluation. Capture only full validations adopted by GEPA, including the verified seed, never probes.
- With `V=10`, reuse, `B=6` and parent/child batches of one improving row each, stop at **2**, keep only seed `0`; with `B=12` exactly one full child fits. Plans separate seed `S`, exploration capacity `B−S`, and `mode="run"` post-tests for every evaluated candidate including the seed (`N × test_size`); bound or label unknown `N` honestly, never assume two.

## Alternatives and consequences

Package-name admission would reopen persistence on every new dataclass. Skipping Griffe for a version bump would hide unrelated breaks. Checking only at iteration boundaries or clipping counters would still spend real work. The chosen rules deny previously misclassified payloads, require an audited inventory and may leave unused budget. Regression coverage belongs in `test_storage_codec.py`, harness `test_harness.py`, `test_gepa_search.py`, `test_search_capture.py` and workflow tests; repeat contract checks on any adapter upgrade.
