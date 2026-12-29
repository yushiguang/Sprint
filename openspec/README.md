# OpenSpec (Sprint)

Sprint uses **OpenSpec 2.x** (`spec-driven` schema) as the change-proposal and behavior-spec layer inside the Layered SSOT framework (`architecture/adr/0001-layered-ssot-and-agent-harness.md`).

## Directory Layout

```text
openspec/
├── config.yaml                  # Project context, artifact rules, and operation guidance
├── README.md                    # This guide
├── specs/                       # Baseline behavioral specifications by domain
│   └── <domain>/spec.md
└── changes/                     # Active proposed changes (one directory per change)
    ├── <change-name>/
    │   ├── proposal.md
    │   ├── specs/<domain>/spec.md   # Delta spec (ADDED / MODIFIED / REMOVED)
    │   ├── design.md
    │   └── tasks.md
    └── archive/                 # Completed and synced changes
```

## Local Setup

OpenSpec CLI is optional for reading specs, and can be installed locally or invoked via `npx`:

```sh
# Recommended global install
npm install -g @fission-ai/openspec@latest && openspec init --scope global

# Or zero-install check via npx
npx --yes @fission-ai/openspec --version
```

> Do **not** run `openspec init --tools <ide>` inside this repository to avoid generating duplicated IDE-specific folders (`.cursor/`, `.claude/`, etc.). Keep project skills strictly in `.agents/skills/` and instructions strictly in `AGENTS.md`.

## Change Workflow

1. **Plan** (`sprint-planner` skill): Read `architecture/generated/agent-index.json`, relevant `openspec/specs/<domain>/spec.md`, and `architecture/registry/invariants.yaml`. Create a change under `openspec/changes/<change-name>/` referencing affected module IDs, `INV-*` invariants, and harness checks.
2. **Implement** (`sprint-implementer` skill): Execute `tasks.md` strictly within declared module boundaries, add tests, and run local verification.
3. **Audit** (`sprint-auditor` skill): Independent clean-context audit of the diff against the OpenSpec delta, `INV-*`, API diff, and import-linter rules. Append gap tasks if not converged.
4. **Sync & Archive** (`sprint-view-sync` skill): Update `architecture/registry/` if needed, regenerate `architecture/generated/`, verify harness `check`, and archive the completed change under `openspec/changes/archive/`.

## GitHub Issue Linkage

- Use GitHub native Issue Types (`Feature` / `Bug` / `Task`) plus secondary labels (`tech-debt`, `rfc`, `docs`, `area:*`).
- Name Issue-linked changes `openspec/changes/issue-<N>-<slug>/` and record `Refs #<N>` in `proposal.md`.
- Link the OpenSpec change/archive path in the PR body and close the Issue with `Closes #<N>`.

