---
name: sprint-implementer
description: Execute scoped Sprint implementation tasks from an OpenSpec tasks.md strictly inside declared module boundaries, add/update invariant verification tests, and run the full local engine and harness checks.
---

# Sprint Implementer

Use this skill after `sprint-planner` has produced an approved OpenSpec change under `openspec/changes/<change-name>/`.

## Procedure

1. **Confirm scope & invariants**:
   - Read `openspec/changes/<change-name>/{proposal,design,tasks}.md` and delta `specs/<domain>/spec.md`.
   - Cross-check every file you will edit in [`architecture/generated/agent-index.json`](../../../architecture/generated/agent-index.json).
   - If implementation requires editing a module or touching an `INV-*` **not** listed in `proposal.md`/`design.md`, **stop** and update the OpenSpec change first (do not silently expand blast radius).
2. **Implement strictly inside declared boundaries**:
   - Follow `packages/engine/AGENTS.md` (PEP 420 namespace, no dev deps in `[project].dependencies`, no new circular imports per Issue #11, preserve `INV-003` v1 wire IDs).
   - Do **not** edit `architecture/generated/` by hand.
   - Never weaken, skip, or delete existing invariant tests or `[tool.importlinter]` contracts.
3. **Write/update tests**:
   - Add or update focused pytest tests covering every changed requirement and touched `INV-*` invariant.
   - Follow existing fixtures and isolation rules (no real credentials, samples, or network calls in unit tests).
4. **Run local verification** (from repo root):
   ```sh
   uv run --directory packages/engine ruff check src tests examples
   uv run --directory packages/engine mypy src
   uv run --directory packages/engine pytest
   uv run --directory packages/engine lint-imports
   uv run --directory packages/engine python tests/packaging/verify.py
   uv run --directory packages/engine python ../../tools/harness/cli.py check
   ```
   - If you changed public API exports or registry metadata, hand off to `sprint-view-sync` (or run `cli.py generate` followed by `cli.py check`).
5. **Mark progress & hand off**:
   - Check off completed items in `openspec/changes/<change-name>/tasks.md`.
   - Hand off the diff and verification output to `sprint-auditor` for independent review.
