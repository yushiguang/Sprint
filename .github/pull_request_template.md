## Change Summary

<!-- Concise summary of what changed and why. -->

## Related Issue / OpenSpec Reference

- **Issue & Labels** (native Issue Type `Feature` / `Bug` / `Task`; secondary labels `tech-debt`, `rfc`, `docs`, `area:*` per [`CONTRIBUTING.md`](../CONTRIBUTING.md)): Closes #
- **OpenSpec change/archive** (e.g., `openspec/changes/<change-id>/` referencing `Issue #N`, or `N/A` for non-behavioral maintenance): 

## Affected Modules & Invariants (`INV-*`)

- **Modules** (`architecture/registry/modules.yaml` — `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization`, `engine`): 
- **Invariants touched / verified** (`architecture/registry/invariants.yaml`): 

## Compatibility Check

- [ ] No unintended public API breaking changes (or documented + reviewed via Griffe report / RFC)
- [ ] v1 storage wire-type IDs remain immutable (`architecture/generated/wire-types-v1.json`)

## Verification Checklist

- [ ] `pytest` passes in `packages/engine`
- [ ] `lint-imports` passes in `packages/engine`
- [ ] Harness `check` passes (registry schema, coverage, INV nodeids, wire-ID guard, generated views freshness)
- [ ] Independent audit completed (against OpenSpec delta & `INV-*` checklist)
