---
name: sprint-view-sync
description: "Synchronize Sprint's Layered SSOT after a converged change: update architecture/registry/*.yaml if needed, regenerate architecture/generated/ via harness CLI, merge and archive completed OpenSpec changes, and verify harness check passes cleanly."
---

# Sprint View Sync

Use this skill after `sprint-auditor` reports **CONVERGED** (or whenever `architecture/registry/*.yaml`, module layout, public API exports, or wire types change).

## Procedure

1. **Update authoritative registry (only if architecture changed)**:
   - `architecture/registry/modules.yaml`: add/move any new/renamed `.py` file under `packages/engine/src/sprint/engine/` so coverage stays 100%.
   - `architecture/registry/invariants.yaml`: add/update `INV-*` entries and ensure every pytest nodeid starts with `tests/` and exists in `uv run pytest --collect-only`.
   - `architecture/registry/capabilities.yaml`: update capability `status` (`shipped` | `pilot-pending` | `experimental` | `proposal`) if milestone state changed.
   - `architecture/model/*.c4`: when domain boundaries, dependencies, key sub-components, or dynamic flows change, update `context.c4`, `domains.c4`, or `views.c4` so domain edges match `modules.yaml` `allowed_dependencies` exactly.
   - Update/close corresponding GitHub Issues (native type `Task` / `Bug` / `Feature`; labels `tech-debt`, `rfc`, `docs`, `area:*`, e.g., Issues #11–#18) via `Closes #<N>` in the PR.
   - Add a new numbered MADR under `architecture/adr/` if a breaking API change, wire migration, or new layer was introduced.
2. **Regenerate deterministic projections** (never edit `architecture/generated/` by hand):
   ```sh
   uv run --directory packages/engine python ../../tools/harness/cli.py generate
   ```
   - This updates `architecture/generated/{api-snapshot,agent-index,wire-types-v1}.json`, which automatically feeds both Agent views and the Living Engine Docs + `llms.txt` / `llms-full.txt` in `apps/docs/`.
   - It refuses silent v1 wire deletions/renames unless `--allow-breaking-wire-change` is explicitly passed (requires an ADR).
3. **Sync and archive OpenSpec change** (if completing an active change):
   - Merge delta specs from `openspec/changes/<change-name>/specs/<domain>/spec.md` into `openspec/specs/<domain>/spec.md`.
   - Move `openspec/changes/<change-name>/` to `openspec/changes/archive/<YYYY-MM-DD>-<change-name>/` (or run `npx --yes @fission-ai/openspec archive <change-name>` if using the CLI), and link the archived path + `Closes #<N>` in the PR.
4. **Verify freshness & integrity** (from repo root):
   ```sh
   npm --prefix apps/docs run likec4:validate
   uv run --directory packages/engine python ../../tools/harness/cli.py check
   uv run --directory packages/engine pytest ../../tools/harness/tests -v
   # When docs, registry, generated JSON, or LikeC4 views changed:
   npm --prefix apps/docs run build && npm --prefix apps/docs run check
   ```
   - Confirm zero drift, Code↔Registry↔LikeC4 alignment, clean UTF-8 JSON (no absolute local paths or timestamps), and clean `git status`.
