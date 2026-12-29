# Docs Agents Guide (`apps/docs`)

Read the root [`AGENTS.md`](../../AGENTS.md) and [`CONTRIBUTING.md`](../../CONTRIBUTING.md) first.

## Scope & Build

- Stack: Fumadocs + Next.js static export + KaTeX, Node.js 22.x (`npm`).
- Local dev: `npm ci && npm run dev` (root path).
- Pages-equivalent check (from `apps/docs/`):
  ```sh
  export NEXT_PUBLIC_BASE_PATH=/Sprint
  npm run typecheck
  npm run build
  npm run check
  ```
- Do not modify `.github/workflows/pages.yml` check names or add `/Sprint` manually to internal `/docs/...` links.

## Source-of-Truth Warning (Phase 4 Pending)

- `content/docs/engine/` contains **historical design docs** (including the legacy `classification_engine` name) and is pending freeze/replacement in Phase 4 (GitHub Issue #13).
- **NEVER** cite `content/docs/engine/` as authoritative current API or capability status.
- Pull current engine API, module boundaries, invariants, and capability status exclusively from:
  - `architecture/registry/*.yaml`
  - `architecture/generated/api-snapshot.json`
  - `architecture/generated/agent-index.json`
  - `packages/engine/README.md`

## Content Rules

- All examples and metrics must use rewritten synthetic/teaching data; NEVER commit raw annotations, credentials, private chat links, or production business data.
- `search.json` is built statically from MDX titles and body paragraphs—keep public content free of sensitive info.
- Keep `meta.json` ordering synchronized whenever adding, moving, or removing MDX pages.
