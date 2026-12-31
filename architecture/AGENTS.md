# Architecture Agents Guide (`architecture/`)

Read the root [`AGENTS.md`](../AGENTS.md) and [`CONTRIBUTING.md`](../CONTRIBUTING.md) first.

## Directory Structure

- `likec4.config.json`: LikeC4 project config (`sprint`, excludes `node_modules`, `adr`, `generated`, `registry`).
- `model/*.c4`: Authoritative LikeC4 Architecture-as-Code model:
  - `spec.c4`: Element kinds (`actor`, `external`, `system`, `domain`, `component`, `store`), tags, and relation kinds (`depends`, `persists`, `invokes`, `observes`).
  - `context.c4`: L1 system context (`business_app`, `review_team`, `sprint_engine`, `task_storage`, `model_gateway`, `dspy_framework`, `gepa_optimizer`).
  - `domains.c4`: L2/L3 internals for the 7 `sprint_engine.<id>` domains with exact `modules.yaml` `allowed_dependencies` edges (17 edges).
  - `views.c4`: 9 interactive views — static (`index`, `engine_domains`, `domain_engine`, `domain_optimization`, `domain_diagnostics`, `domain_storage`) and dynamic (`flow_optimize_run`, `flow_diagnose_review`, `flow_recovery_commit`).
- `mcp-likec4.example.json`: Clean stdio MCP config for `@likec4/mcp` (`npx -y @likec4/mcp architecture`) so local AI agents can query elements, relations, and views directly.
- `registry/schemas/*.schema.json`: Strict JSON Schema (Draft 2020-12, `additionalProperties: false`) for all registry YAML files.
- `registry/modules.yaml`: Authoritative mapping of 100% of `.py` files (40 files) under `packages/engine/src/sprint/engine/` into 7 domains (`storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization`, `engine`).
- `registry/invariants.yaml`: Hard invariants (`INV-001`..`INV-015`) with real verified pytest nodeids or static checks.
- `registry/capabilities.yaml`: Capability ledger (`CAP-001`..`CAP-013`) with status in `{shipped, pilot-pending, experimental, proposal}`.
- `adr/`: Architecture Decision Records in MADR format (`0001-layered-ssot-and-agent-harness.md` through `0006-invert-model-gateway-and-inference-spec.md`).
- `generated/`: Deterministic machine-readable projections (`api-snapshot.json`, `agent-index.json`, `wire-types-v1.json`). **Never edit by hand.**

> Tech debt and roadmap TODOs are tracked in GitHub Issues (`gh issue list --label tech-debt`, native type `Task`/`Feature`, Issues #11–#18), not in a registry YAML file.

## Editing Rules

1. **Registry & LikeC4 alignment**:
   - Keep `schema_version: 1` and validate against `registry/schemas/*.schema.json`.
   - Every `.py` file under `packages/engine/src/sprint/engine/` (excluding `__pycache__`) MUST belong to exactly one module in `modules.yaml`.
   - Every `likec4_id` in `modules.yaml` MUST be declared in `model/*.c4`, and domain-to-domain edges in `domains.c4` MUST match `modules.yaml` `allowed_dependencies` exactly (enforced by `tools/harness/likec4_guard.py`).
   - Every pytest entry in `invariants.yaml` `verification_tests` MUST start with `tests/` and exist in `uv run pytest --collect-only`.
   - Static-only invariants (e.g., `INV-011`) declare static check IDs in both `verification_tests` and `static_checks`.
2. **ADRs**:
   - Add a new numbered MADR file for breaking public API changes, v1 wire-ID migrations, new architectural layers, or new hard invariants.
   - Never rewrite accepted historical ADRs; supersede them with a new ADR.
3. **Generated views**:
   - Always regenerate via the harness CLI after modifying `registry/*.yaml`, public exports, or wire types.
   - Regenerating `architecture/generated/*.json` automatically feeds both Agent views (`agent-index.json`, `api-snapshot.json`, `wire-types-v1.json`) and the Living Engine Docs + `llms.txt` / `llms-full.txt` in `apps/docs/` (via `apps/docs/lib/ssot.ts`).
   - Never commit absolute local paths or timestamps in `generated/`.

## Verification & Query Commands (from repo root)

```sh
# Validate registry schemas, 100% file coverage, pytest nodeids, wire-ID guard, import-linter, and Code↔Registry↔LikeC4 alignment
uv run --directory packages/engine python ../../tools/harness/cli.py validate

# Regenerate architecture/generated/{api-snapshot,agent-index,wire-types-v1}.json
# (Refuses v1 wire deletions/renames unless --allow-breaking-wire-change is explicitly passed)
uv run --directory packages/engine python ../../tools/harness/cli.py generate

# Full check: validate + generated freshness diff (optional --base-ref <git-ref> for Griffe API diff)
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine python ../../tools/harness/cli.py check --base-ref <git-ref>

# Official LikeC4 DSL validation (via local install in apps/docs)
npm --prefix apps/docs run likec4:validate

# Export full LikeC4 graph JSON for agent/script inspection
npx --prefix apps/docs likec4 export json architecture -o /tmp/likec4-export.json

# Harness unit tests
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
