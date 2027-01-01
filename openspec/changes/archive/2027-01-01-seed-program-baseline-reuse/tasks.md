# Tasks

## 1. Seed Program Baseline Reuse Matching (`engine`)

- [x] 1.1 Update `verify()` in `packages/engine/src/sprint/engine/workflows/baseline_reuse.py` so `kind == "search"` accepts `actual_program == program_id` OR `(source.candidate_id == "0" and meta.program_id == program_id)`, while rejecting non-baseline candidates (`cid != "0"`) and preserving strict `model_id`, `model_fingerprint`, `dataset_version`, and offline rescoring checks (`INV-001`, `INV-008`, `INV-010`, `INV-013`).
- [x] 1.2 Update `auto` mode scanning in `packages/engine/src/sprint/engine/workflows/baseline_reuse.py` for `run.mode in ("search", "run")` to match `search:{run_id}:0` when `run.program_id == program_id` (alongside `prog:{run_id}:{cid}`), and silently skip uncaptured prior search runs (`validation_dataset_version is None` with no `validation_records` binding and empty `validation_records_digests`) while keeping tampered captured runs fail-closed with warnings.

## 2. Regression Tests (`engine`)

- [x] 2.1 Add regression tests in `packages/engine/tests/workflows/test_baseline_reuse.py` verifying that an original seed `prog-<seed>` after a successful captured search (`mode="search"` and `mode="run"`) reuses `search:<prev_run_id>:0` in both `auto` and explicit modes with `seed_val_calls == 0` and zero seed task-LM calls (`INV-008`, `INV-012`, `INV-013`).
- [x] 2.2 Add negative regression tests in `packages/engine/tests/workflows/test_baseline_reuse.py` confirming rejection of `search:<prev_run_id>:1` for `prog-<seed>`, rejection when `spec`, `inference`, or `model_fingerprint` changes (`INV-001`, `INV-010`, `INV-013`), and clean silent skipping of uncaptured prior searches in `auto` mode without false `verification_failed` warnings.

## 3. Final Verification

- [x] 3.1 Run full engine and harness checks (`uv run --directory packages/engine ruff check src tests examples`, `mypy src`, `pytest`, `lint-imports`, `python tests/packaging/verify.py`, `python ../../tools/harness/cli.py check`, `pytest ../../tools/harness/tests -v`) and verify zero errors or drift.

## Workflow follow-up

- Run independent audit (`sprint-auditor`) on the PR 1 diff and resolve any findings.
- Run `sprint-view-sync` and archive `openspec/changes/seed-program-baseline-reuse` before merging PR 1.
