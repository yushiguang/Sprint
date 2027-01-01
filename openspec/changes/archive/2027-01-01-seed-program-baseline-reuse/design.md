# Design: seed-program-baseline-reuse

## Context

See `proposal.md` for motivation. Today:
- `_seal_search` (`workflows/optimization.py`) exports candidate `"0"` as `spec:<run_id>:0` and `prog:<run_id>:0` after checking `exported_spec.spec_digest == prog.spec_digest`, while recording the input seed `prog-<seed>` in `RunRecord.program_id` and `_RunMetadata.program_id`.
- `validation.search_evidence` (`workflows/validation.py`) verifies `_history` (proving `run.program_id == meta.program_id`, unchanged `datasets[version]` and `programs[run.program_id]`, matching `spec_digest`, `model_id`, `model_fingerprint`, `finish:<run_id>`) and `_candidate_bundle` (proving `cid == "0"` has `prog.spec_digest == meta.spec_digest`, `prog.model_id == meta.model_id`, `prog.inference == seed_prog.inference`).
- `resolve_baseline_validation` (`workflows/baseline_reuse.py`) checks only `actual_program == program_id` in `verify()` and `prefix == f"prog:{run_id}"` in `auto` scanning, missing the proven equivalence between `cid == "0"` and `meta.program_id`.

## Goals / Non-Goals

**Goals:**
- Allow `task.optimize(seed_program_id, ...)` to reuse a prior successful captured search's baseline `"0"` in both `auto` and explicit `search:<prev_run_id>:0` modes.
- Preserve every Scope I security and provenance check (`dataset_version`, `spec_digest`, `model_id`, `inference`, `model_fingerprint`, 100% validation coverage, `records_digest`, offline rescoring, tamper detection).
- Avoid false `verification_failed` warnings in `auto` mode when scanning legitimate uncaptured prior searches (`capture_search_predictions=False`).

**Non-Goals:**
- Changing candidate `"0"` export naming (`prog:<run_id>:0` / `spec:<run_id>:0`).
- Cross-Program reuse across distinct `Program` IDs sharing a `spec_digest` (Scope II).

## Decisions

1. **Match `source.candidate_id == "0" and meta.program_id == program_id` in `baseline_reuse.py` rather than changing `_seal_search` candidate IDs**
   - Rationale: Keeps `spec:<run_id>:0` (`search_run_id=run_id`) and `prog:<run_id>:0` append-only provenance intact, avoids breaking `_candidate_bundle` and existing `test_baseline_reuse.py` assertions on `prog:s:0`, and restricts the fix to one module (`engine`).
   - Alternative considered: Bind candidate `"0"` directly to `run.program_id` during `_seal_search`; rejected because it breaks candidate provenance (`spec.search_run_id`), `_candidate_bundle`, and existing tests.

2. **Add `run.program_id == program_id` branch to `auto` scanning for `run.mode in ("search", "run")`**
   - Rationale: In `reversed(repo.root["runs"])`, if `prefix == f"prog:{run_id}"` use `search:{run_id}:{cid}`; else if `run.program_id == program_id` use `search:{run_id}:0`. Both branches cannot collide because `_check_search_keys` prevents a pre-existing `run.program_id` from carrying prefix `prog:{run_id}:`.

3. **Distinguish uncaptured searches from corrupted captured searches in `auto` mode**
   - Rationale: `RuntimeConfig.capture_search_predictions` defaults to `False`. If `run.mode in ("search", "run")` was never captured (`result_search.validation_dataset_version is None` and no `f"{run_id}:0"` entry in `root.get("validation_records", {})` and empty `meta.validation_records_digests`), `auto` skips it silently so `reason` stays `"no_matching_validation"` with zero spurious warnings. If capture was enabled (`validation_dataset_version is not None`) and digests or records were tampered/missing (e.g., `test_search_proof_shared_with_diagnosis[missing_digest]`), `verify()` still runs and fails closed with `verification_failed` warning.

## Blast Radius

| Module ID | Allowed Dependencies | Affected Files | Primary Tests |
| --- | --- | --- | --- |
| `engine` | `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization` | `workflows/baseline_reuse.py` | `tests/workflows/test_baseline_reuse.py`, `tests/workflows/test_execution_bindings.py`, `tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py` |

- **Circular imports (Issue #11)**: Zero new imports or module dependencies.
- **File size (Issue #12)**: `baseline_reuse.py` is 181 LOC; change adds ~20 lines.

## Invariant & Compatibility Matrix

| Invariant | Impact | Enforcement |
| --- | --- | --- |
| `INV-001` | Test-split isolation preserved; `search_evidence` enforces validation-only evidence | `tests/workflows/test_baseline_reuse.py` |
| `INV-008` | Offline rescoring parity, `records_digest`, and objective checks run identically for `prog-<seed>` | `tests/workflows/test_baseline_reuse.py` |
| `INV-010` | `load_program_bundle` verifies `run.program_id` and `prog:<run_id>:0` against immutable historical roots | `tests/workflows/test_baseline_reuse.py` |
| `INV-012` | Pinned reuse binding (`source_ref="search:<r>:0"`) preserved in `request_key` for idempotent retries | `tests/workflows/test_execution_bindings.py`, `tests/workflows/test_baseline_reuse.py` |
| `INV-013` | Candidate `"1"` rejected for `prog-<seed>`; corrupted captured evidence still fails closed | `tests/workflows/test_baseline_reuse.py` |

## Risks / Trade-offs

- [Auto scan skipping uncaptured runs might mask a storage bug if `validation_dataset_version` was forged to `None`] → Check `search.validation_dataset_version is None and f"{run_id}:0" not in repo.root.get("validation_records", {}) and not meta.validation_records_digests` AND only skip in `auto` mode; explicit `baseline_evaluation="search:<uncaptured>:0"` still fails closed via `validation.search_evidence` with `ObjectNotFoundError`.

## Verification

```sh
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
