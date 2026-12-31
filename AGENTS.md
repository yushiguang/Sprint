# Sprint — Agent Guide

Single cross-tool instructions file for Antigravity, Cursor, Claude Code, Codex, Copilot, and Gemini CLI.
Do **not** create `CLAUDE.md` or duplicate IDE-specific skill folders (`.cursor/`, `.claude/`). Project skills live strictly in `.agents/skills/`.
For GitHub Issues (native types `Feature` / `Bug` / `Task`, labels `tech-debt` / `rfc` / `docs` / `area:*`), and PR conventions, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Repository Map

| Path | Purpose | Sub-guide |
| --- | --- | --- |
| `packages/engine/` | Standalone Python 3.12 package `sprint-engine` (`sprint.engine`, DSPy 3.5.1 + GEPA 0.1.4) | [`packages/engine/AGENTS.md`](packages/engine/AGENTS.md) |
| `apps/docs/` | Fumadocs Living Engine Docs (`content/docs/engine/`), LikeC4 `/architecture/` explorer, `llms.txt` / `llms-full.txt`, and frozen archive (`content/docs/archive/engine-v0-design/`) | [`apps/docs/AGENTS.md`](apps/docs/AGENTS.md) |
| `architecture/` | Layered SSOT registry, schemas, LikeC4 C4 model (`model/*.c4`), ADRs, MCP config, and generated views | [`architecture/AGENTS.md`](architecture/AGENTS.md) |
| `tools/harness/` | Deterministic validator (incl. Code↔Registry↔LikeC4 guard), generator, wire-ID guard, and API-snapshot CLI | [`tools/harness/cli.py`](tools/harness/cli.py) |
| `openspec/` | OpenSpec 2.x baseline domain specs and active change proposals | [`openspec/README.md`](openspec/README.md) |
| `.agents/skills/` | Cross-agent workflow skills (`sprint-planner`, `sprint-implementer`, `sprint-auditor`, `sprint-view-sync`) | below |

## Single Source of Truth (Layered SSOT)

1. **Architecture & Invariants**: `architecture/registry/{modules,invariants,capabilities}.yaml` and LikeC4 model `architecture/model/*.c4` (ADR: `architecture/adr/0001-layered-ssot-and-agent-harness.md`; MCP example: [`architecture/mcp-likec4.example.json`](architecture/mcp-likec4.example.json)).
2. **Impact-Routing Index (read first)**: [`architecture/generated/agent-index.json`](architecture/generated/agent-index.json) — maps all 40 engine files to module ID, layer, LikeC4 ID, applicable `INV-*` invariants, verification tests, and exported public symbols.
3. **API & Wire Baselines**: `architecture/generated/api-snapshot.json` (Griffe public API, 52 top-level exports) and `architecture/generated/wire-types-v1.json` (114 persisted wire IDs, `schema_version=2`, `obj:v2:`).
4. **Behavioral Change Specs**: `openspec/specs/<domain>/spec.md` and `openspec/changes/<change-name>/`.
5. **Tech Debt & Roadmap TODOs**: GitHub Issues (`gh issue list --label tech-debt`, Issues #11–#18).
6. **Code & Tests**: `packages/engine/src/sprint/engine/` and `packages/engine/tests/`.

> `apps/docs/content/docs/engine/` is the SSOT-driven Living Engine Docs (projected from `architecture/generated/*.json` + LikeC4; also exported as `/llms.txt` and `/llms-full.txt`). Frozen read-only historical essays live under `apps/docs/content/docs/archive/engine-v0-design/` — never edit them or cite them as current API truth.

## Engine Module IDs (7 Domains, 40 Files)

`storage` (`foundation`), `runtime` (`runtime`), `core` (`domain`), `evaluation` (`domain`), `diagnostics` (`domain`), `optimization` (`integration`; GEPA is one built-in optimizer backend), `engine` (`workflow`). See `architecture/registry/modules.yaml`.

## Mandatory Workflow

1. **Explore & Propose** ([`sprint-planner`](.agents/skills/sprint-planner/SKILL.md)): Read `architecture/generated/agent-index.json`, `openspec/specs/`, and `invariants.yaml`. Author an OpenSpec change (`proposal.md`, delta `spec.md`, `design.md`, `tasks.md`) citing affected module IDs and `INV-*` invariants before editing code.
2. **Scoped Implement** ([`sprint-implementer`](.agents/skills/sprint-implementer/SKILL.md)): Execute `tasks.md` strictly within declared module boundaries. Add/update tests for every touched `INV-*`.
3. **Independent Audit** ([`sprint-auditor`](.agents/skills/sprint-auditor/SKILL.md)): Run clean-context adversarial review against the OpenSpec delta, `INV-*`, Griffe diff, and `import-linter`. Append gap tasks if not converged; auditor never edits production code.
4. **Sync & Verify** ([`sprint-view-sync`](.agents/skills/sprint-view-sync/SKILL.md)): Update registry YAML if architecture changed, regenerate `architecture/generated/`, verify harness `check`, and archive completed OpenSpec changes.

## Key Commands (from repo root)

```sh
# Engine verification
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py

# Harness verification & generation
uv run --directory packages/engine python ../../tools/harness/cli.py validate
uv run --directory packages/engine python ../../tools/harness/cli.py generate
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine python ../../tools/harness/cli.py check --base-ref <git-ref>
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```

## Non-Negotiable Rules

### DO
- Read `architecture/generated/agent-index.json` before modifying any file under `packages/engine/src/`.
- Preserve `INV-001`..`INV-015`, especially test-split isolation (`INV-001`), gold-label exclusion (`INV-002`), and persisted wire-ID immutability (`INV-003`).
- Keep `sprint` as a PEP 420 namespace package (no `src/sprint/__init__.py`).
- Run `harness check` and relevant engine checks before claiming completion.

### NEVER
- NEVER edit `architecture/generated/` by hand; always use `cli.py generate`.
- NEVER add dev/harness packages to `packages/engine/pyproject.toml` `[project].dependencies` (keep only `dspy==3.5.1` and `gepa==0.1.4`).
- NEVER remove/rename persisted wire type IDs tracked in `architecture/generated/wire-types-v1.json` without an explicit migration ADR and `--allow-breaking-wire-change`.
- NEVER introduce new circular imports (Issue #11) or weaken `import-linter` contracts / `INV-*` tests to make checks pass.
- NEVER commit real samples, credentials, or raw model logs.
