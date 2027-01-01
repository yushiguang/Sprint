# Proposal: seed-program-baseline-reuse

## Why

In real end-to-end optimization runs (`15bfcade`), re-running `task.optimize(seed_program_id, ...)` against the same bound seed `Program` (`prog-<seed>`) after a successful captured search fails to reuse the prior search's baseline candidate `"0"` validation evidence (`reused=False, reason="no_matching_validation"` in `auto` mode, and `Baseline program_id mismatch` for explicit `search:<prev_run_id>:0`). Users are forced to switch `--program` to the exported `prog:<prev_run_id>:0` ID even though candidate `"0"` was produced directly from `prog-<seed>` with identical `spec_digest`, `model_id`, `inference`, and `model_fingerprint`.

## What Changes

- Update `resolve_baseline_validation` in `workflows/baseline_reuse.py` so `search:<run_id>:0` evidence matches both the exported baseline ID (`prog:<run_id>:0`) and the originating seed `Program` ID (`run.program_id` / `meta.program_id`), strictly restricted to `candidate_id == "0"`.
- Update `auto` mode scanning for `run.mode in ("search", "run")` to consider `search:<run_id>:0` when `run.program_id == program_id`, in addition to `prog:<run_id>:<cid>`.
- Silently skip historical search runs that were executed with `capture_search_predictions=False` (no captured `validation_dataset_version` and no `validation_records` bindings) during `auto` scanning so uncaptured searches do not emit spurious `verification_failed` warnings, while keeping tampered/corrupted captured runs fail-closed with warnings.
- Add regression tests in `tests/workflows/test_baseline_reuse.py` covering `auto` reuse, explicit `search:<run_id>:0` reuse, rejection of `search:<run_id>:1`, rejection on changed `spec` / `inference` / `model_fingerprint`, and silent skip of uncaptured runs.

## Capabilities

### New Capabilities

### Modified Capabilities

- `optimization`: Extend Scope I baseline validation reuse so a search run's baseline candidate `"0"` evidence is reusable by both `prog:<run_id>:0` and its originating seed `run.program_id`, while uncaptured search runs are skipped cleanly in `auto` mode.

## Impact

- **Affected modules**: `engine` (`packages/engine/src/sprint/engine/workflows/baseline_reuse.py`), plus `packages/engine/tests/workflows/test_baseline_reuse.py`.
- **Impacted invariants**: `INV-001` (test-split isolation), `INV-008` (offline rescoring parity), `INV-010` (Program/Spec provenance), `INV-012` (pinned reuse request identity), `INV-013` (captured search validation integrity).
- **Compatibility**: Zero public API changes (`INV-011`) and zero Schema v2 wire changes (`INV-003`). Strictly additive bugfix; no ADR required.

## Non-goals

- Do NOT change `_seal_search` or `_candidate_bundle` candidate naming (`spec:<run_id>:0` / `prog:<run_id>:0` provenance remains intact).
- Do NOT implement cross-Program reuse across distinct `Program` IDs that merely share a `spec_digest` (Scope II).
- Do NOT address `SEALING` storage duplication (PR 2: `dedup-sealed-search-persistence`) or budget-exhausted iteration/gateway semantics (PR 3: `gateway-budget-graceful-stop`).
