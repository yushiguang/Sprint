# Architecture Agents Guide (`architecture/`)

Read the root [`AGENTS.md`](../AGENTS.md) and [`CONTRIBUTING.md`](../CONTRIBUTING.md) first.

## Directory Structure

- `registry/schemas/*.schema.json`: Strict JSON Schema (Draft 2020-12, `additionalProperties: false`) for all registry YAML files.
- `registry/modules.yaml`: Authoritative mapping of 100% of `.py` files under `packages/engine/src/sprint/engine/` into 7 domains (`storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization`, `engine`).
- `registry/invariants.yaml`: Hard invariants (`INV-001`..`INV-015`) with real verified pytest nodeids or static checks.
- `registry/capabilities.yaml`: Capability ledger (`CAP-001`..`CAP-012`) with status in `{shipped, pilot-pending, experimental, proposal}`.
- `adr/`: Architecture Decision Records in MADR format (starting with `0001-layered-ssot-and-agent-harness.md`).
- `generated/`: Deterministic machine-readable projections (`api-snapshot.json`, `agent-index.json`, `wire-types-v1.json`). **Never edit by hand.**

> Tech debt and roadmap TODOs are tracked in GitHub Issues (`gh issue list --label tech-debt`, native type `Task`/`Feature`, Issues #11–#18), not in a registry YAML file.

## Editing Rules

1. **Registry changes**:
   - Keep `schema_version: 1` and validate against `registry/schemas/*.schema.json`.
   - Every `.py` file under `packages/engine/src/sprint/engine/` (excluding `__pycache__`) MUST belong to exactly one module in `modules.yaml`.
   - Every pytest entry in `invariants.yaml` `verification_tests` MUST start with `tests/` and exist in `uv run pytest --collect-only`.
   - Static-only invariants (e.g., `INV-011`) declare static check IDs in both `verification_tests` and `static_checks`.
2. **ADRs**:
   - Add a new numbered MADR file for breaking public API changes, v1 wire-ID migrations, new architectural layers, or new hard invariants.
   - Never rewrite accepted historical ADRs; supersede them with a new ADR.
3. **Generated views**:
   - Always regenerate via the harness CLI after modifying `registry/*.yaml`, public exports, or wire types.
   - Never commit absolute local paths or timestamps in `generated/`.

## Harness Commands (run from repo root)

```sh
# Validate schemas, 100% file coverage, pytest nodeids, wire-ID guard, and import-linter
uv run --directory packages/engine python ../../tools/harness/cli.py validate

# Regenerate architecture/generated/{api-snapshot,agent-index,wire-types-v1}.json
# (Refuses v1 wire deletions/renames unless --allow-breaking-wire-change is explicitly passed)
uv run --directory packages/engine python ../../tools/harness/cli.py generate

# Full check: validate + generated freshness diff
uv run --directory packages/engine python ../../tools/harness/cli.py check

# Full check + Griffe public API breaking-change check against a git ref
uv run --directory packages/engine python ../../tools/harness/cli.py check --base-ref <git-ref>

# Harness unit tests
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
