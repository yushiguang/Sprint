# Docs Agents Guide (`apps/docs`)

Read the root [`AGENTS.md`](../../AGENTS.md) and [`CONTRIBUTING.md`](../../CONTRIBUTING.md) first.

## Scope & Build

- Stack: Fumadocs + Next.js 16 static export + React 19 + KaTeX + LikeC4 (`likec4@1.61.1`), Node.js 22.x (`npm`).
- Local dev: `npm ci && npm run dev` (generates `public/likec4-views.js` via `likec4:gen`, then starts Next dev server).
- LikeC4 scripts (from `apps/docs/`):
  - `npm run likec4:validate` — runs `likec4 validate ../../architecture`
  - `npm run likec4:gen` — generates Shadow DOM webcomponent bundle (`public/likec4-views.js`, gitignored)
  - `npm run likec4:build` — builds both `public/likec4-views.js` and standalone SPA explorer into `out/architecture/`
- Pages-equivalent check (from `apps/docs/`):
  ```sh
  export NEXT_PUBLIC_BASE_PATH=/Sprint
  npm run likec4:validate
  npm run typecheck
  npm run build
  npm run check
  ```
- Do not modify `.github/workflows/pages.yml` check names or add `/Sprint` manually to internal `/docs/...` links.

## Interactive LikeC4 Views

- **Standalone Explorer**: served at `${NEXT_PUBLIC_BASE_PATH}/architecture/` (`out/architecture/index.html`, hash routes `#/view/<viewId>/`).
- **MDX Embeds** (registered in `mdx-components.tsx`, Shadow DOM wrapper in `components/likec4-embed.tsx`):
  - `<ArchitectureExplorerCard viewId="engine_domains" />`
  - `<LikeC4Embed viewId="index" title="..." height={420} caption="..." />`
  - Dynamic views support `diagram`/`sequence` toggle: `<LikeC4Embed viewId="flow_optimize_run" dynamicVariant="sequence" height={540} />`
- Guide page: `content/docs/architecture.mdx`. Source model: `../../architecture/model/*.c4` (MCP config: `../../architecture/mcp-likec4.example.json`).

## Source-of-Truth Warning (Phase 4 Pending)

- `content/docs/engine/` contains **historical design docs** (including the legacy `classification_engine` name) and is pending freeze/replacement in Phase 4 (GitHub Issue #13).
- **NEVER** cite `content/docs/engine/` as authoritative current API or capability status.
- Pull current engine API, module boundaries, invariants, and capability status exclusively from:
  - `architecture/registry/*.yaml` & `architecture/model/*.c4`
  - `architecture/generated/api-snapshot.json`
  - `architecture/generated/agent-index.json`
  - `packages/engine/README.md`

## Content Rules

- All examples and metrics must use rewritten synthetic/teaching data; NEVER commit raw annotations, credentials, private chat links, or production business data.
- `search.json` is built statically from MDX titles and body paragraphs—keep public content free of sensitive info.
- Keep `meta.json` ordering synchronized whenever adding, moving, or removing MDX pages.
