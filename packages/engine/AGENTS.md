# Engine Agents Guide (`packages/engine`)

Read the root [`AGENTS.md`](../../AGENTS.md) and [`CONTRIBUTING.md`](../../CONTRIBUTING.md) first.

## Package Facts

- Distribution: `sprint-engine` (`0.2.0`), import path: `sprint.engine` (PEP 420 namespace: **no** `src/sprint/__init__.py`).
- Runtime deps (`[project].dependencies`): strictly `dspy==3.5.1` and `gepa==0.1.4`. **Never** add dev/harness deps here.
- Dev/harness deps (`[dependency-groups].dev`): `build`, `mypy`, `pytest`, `ruff`, `griffe`, `import-linter`, `jsonschema`, `pyyaml`.
- Impact-routing index: [`../../architecture/generated/agent-index.json`](../../architecture/generated/agent-index.json). Check your target file there **before** editing to see its `module_id`, `layer`, applicable `INV-*` invariants, `primary_tests`, and exported symbols.

## Commands (run from `packages/engine/` or via `--directory packages/engine`)

```sh
uv sync --locked
uv run ruff check src tests examples
uv run mypy src
uv run pytest
uv run lint-imports
uv run python tests/packaging/verify.py
uv run python ../../tools/harness/cli.py check
```

For PR breaking-change detection (from repo root):
```sh
uv run --directory packages/engine python ../../tools/harness/cli.py check --base-ref <git-ref>
```

## Module & Layer Rules

- 7 domains in `architecture/registry/modules.yaml`:
  - `storage` (`foundation`)
  - `runtime` (`runtime`)
  - `core`, `evaluation`, `diagnostics` (`domain`)
  - `optimization` (`integration`; GEPA is one built-in optimizer backend)
  - `engine` (`workflow`)
- Internal layering is enforced by 8 `[tool.importlinter]` contracts in `pyproject.toml`.
- Existing circular imports (tracked in GitHub Issue #11) are allowlisted via `ignored_imports` strictly as legacy debt (`results -> _evaluation`, `workflows.{evaluation,optimization,samples} -> _managed`, `evidence -> diagnostics`). **Never** add new circular imports or expand `ignored_imports`.
- Avoid growing existing >1,000 LOC files unnecessarily (GitHub Issue #12); extract focused helpers inside the same module when appropriate.

## Critical Engine Invariants

- **Test-split isolation (`INV-001`, `INV-013`)**: Held-out test split must never enter search or reflection. Search validation evidence is strictly scoped to the validation split.
- **Gold label exclusion (`INV-002`)**: Examples declare explicit `.with_inputs(...)`; gold labels are restricted to scoring.
- **Persisted wire compatibility (`INV-003`, `INV-015`)**: Persisted wire type IDs (114 types, `schema_version=2`, `obj:v2:`, tracked in `architecture/generated/wire-types-v1.json`) are immutable without an explicit migration ADR and `--allow-breaking-wire-change`. Use safe allowlisted JSON-only serialization.
- **Concurrency & commit safety (`INV-004`, `INV-005`, `INV-012`)**: Validate `expected_revision`; handle `CommitUnconfirmed` via `resolve_commit` with the same `run_id`; keep cancellation vs committed results consistent.
- **Evaluation & isolation (`INV-006`, `INV-007`, `INV-008`, `INV-009`, `INV-010`, `INV-014`)**: Isolate search/reflection traces (and keep reflection independent of `InferenceSpec`), enforce strict output schemas and distinguish invalid output from model errors, keep online vs stateless `DatasetEvaluator.evaluate_predictions` scoring parity, enforce `model_fingerprint` evidence digests, keep multi-process program restoration, and isolate per-thread DSPy context.
- **Public API boundary (`INV-011`)**: Only export intended symbols via `__all__` and documented public submodules (`architecture/generated/api-snapshot.json`). Keep internal `_*.py` modules private.
