---
name: sprint-planner
description: Plan a Sprint change by reading architecture/generated/agent-index.json, openspec/specs/, and architecture/registry/invariants.yaml, and authoring an OpenSpec 2.x change proposal (proposal.md, delta spec.md, design.md, tasks.md) with blast-radius and INV-* checklists before any production code edits.
---

# Sprint Planner

Use this skill **before** editing code for any feature, bugfix touching engine invariants, refactor, or API/storage change.

## Inputs to Read First

1. [`architecture/generated/agent-index.json`](../../../architecture/generated/agent-index.json) — look up every candidate file to get `module_id`, `layer`, `likec4_id`, applicable `INV-*` IDs, `primary_tests`, and exported symbols.
2. Relevant baseline specs in `openspec/specs/<domain>/spec.md` (`task-management`, `evaluation-scoring`, `optimization`, `diagnostics`).
3. [`architecture/registry/invariants.yaml`](../../../architecture/registry/invariants.yaml) and open GitHub tech-debt issues (`gh issue list --label tech-debt`, Issues #11–#18).
4. For cross-domain changes, consult LikeC4 views in `architecture/model/views.c4` (`index`, `engine_domains`, `domain_*`, `flow_*`) via `@likec4/mcp` ([`architecture/mcp-likec4.example.json`](../../../architecture/mcp-likec4.example.json)) or `npx --prefix apps/docs likec4 export json architecture`.
5. [`openspec/config.yaml`](../../../openspec/config.yaml) for mandatory artifact rules.

Do **not** cite `apps/docs/content/docs/engine/` as current API truth (Issue #13).

## Outputs to Produce

Create `openspec/changes/<change-name>/` (use `issue-<N>-<slug>` when linked to a GitHub Issue) containing:

1. `proposal.md`:
   - Problem statement, goal, linked GitHub Issue(s) (`Refs #<N>`, noting native type `Feature` / `Bug` / `Task`), and explicit non-goals.
   - Exact affected module IDs (`storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization`, `engine`).
   - Impacted `INV-*` invariants (from `INV-001`..`INV-015`).
   - Compatibility note: public API surface (`INV-011`) and v1 wire type IDs (`INV-003`).
2. `specs/<domain>/spec.md` (delta spec):
   - Use `ADDED` / `MODIFIED` / `REMOVED` requirements with normative `SHALL` / `MUST`.
   - Concrete `Given` / `When` / `Then` scenarios linked to test or harness checks.
3. `design.md`:
   - Blast-radius table: module IDs, `allowed_dependencies`, `primary_tests`, and affected files.
   - Invariant checklist (`INV-*`) and enforcement mechanism (`pytest`, `import-linter`, `harness:wire-types-v1`, `griffe:api-snapshot`).
   - Explicit check that no new circular imports (Issue #11) are introduced and >1,000 LOC files (Issue #12) are not bloated unnecessarily.
   - Required verification commands.
4. `tasks.md`:
   - Small, ordered, independently verifiable tasks strictly scoped to the declared module boundaries.
   - Explicit test tasks for every touched `INV-*`.
   - Final verification step running engine checks and harness `check`.

## Guardrails

- Do **not** edit production source files while planning.
- If the change breaks public API or removes/renames a v1 wire type ID, flag the need for a new ADR under `architecture/adr/` before proceeding to implementation.
