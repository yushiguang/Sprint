# Docs Agents Guide (`apps/docs`)

Read the root [`AGENTS.md`](../../AGENTS.md) and [`CONTRIBUTING.md`](../../CONTRIBUTING.md) first.

## Scope & Build

- Stack: Fumadocs + Next.js 16 static export + React 19 + KaTeX + LikeC4 (`likec4@1.61.1`), Node.js 22.x (`npm`).
- Local dev: `npm ci && npm run dev` (generates `public/likec4-views.js` via `likec4:gen`, then starts Next dev server).
- Key scripts (from `apps/docs/`):
  - `npm run likec4:validate` — runs `likec4 validate ../../architecture`
  - `npm run likec4:gen` — generates Shadow DOM webcomponent bundle (`public/likec4-views.js`, gitignored)
  - `npm run likec4:build` — builds both `public/likec4-views.js` and standalone SPA explorer into `out/architecture/`
  - `npm run llms:build` — emits static `out/llms.txt` and `out/llms-full.txt` (living engine docs + SSOT summary, excluding frozen archive)
- Pages-equivalent check (from `apps/docs/`):
  ```sh
  export NEXT_PUBLIC_BASE_PATH=/Sprint
  npm run likec4:validate
  npm run typecheck
  npm run build
  npm run check
  ```
- Do not modify `.github/workflows/pages.yml` check names or add `/Sprint` manually to internal `/docs/...` links.

## Living Engine Docs & SSOT Projections

- `content/docs/engine/` contains the 8 **SSOT-driven Living Engine Docs** (`index`, `quickstart`, `domains`, `workflows`, `capabilities`, `invariants`, `api`, `governance`).
- Do **not** manually duplicate API signatures, invariants, capabilities, or module file lists in MDX. Use the build-time SSOT loader (`lib/ssot.ts`) and interactive components (`components/ssot/`, registered in `mdx-components.tsx`):
  - `<ModulesDirectory />` — 7 domains & 32 files (optional `layer`)
  - `<CapabilitiesMatrix />` — `CAP-001`..`CAP-012` (optional `defaultStatus`)
  - `<InvariantsCatalog />` — `INV-001`..`INV-015` (optional `defaultSeverity`)
  - `<ApiReference />` — 27 top-level exports + 15 public submodules from `api-snapshot.json` (optional `defaultScope`)
  - `<WireTypesSummary />` — 103 frozen v1 persisted wire-type IDs (`INV-003`, optional `defaultExpanded`)
- `npm run build` automatically runs `llms:build` to export `out/llms.txt` and `out/llms-full.txt`; `npm run check` validates both exist and are non-empty.

## Interactive LikeC4 Views

- **Standalone Explorer**: served at `${NEXT_PUBLIC_BASE_PATH}/architecture/` (`out/architecture/index.html`, hash routes `#/view/<viewId>/`).
- **MDX Embeds** (registered in `mdx-components.tsx`, Shadow DOM wrapper in `components/likec4-embed.tsx`):
  - `<ArchitectureExplorerCard viewId="engine_domains" />`
  - `<LikeC4Embed viewId="index" title="..." height={420} caption="..." />`
  - Dynamic views support `diagram`/`sequence` toggle: `<LikeC4Embed viewId="flow_optimize_run" dynamicVariant="sequence" height={540} />`
- Guide page: `content/docs/architecture.mdx`. Source model: `../../architecture/model/*.c4` (MCP config: `../../architecture/mcp-likec4.example.json`).

## Frozen Historical Archive

- `content/docs/archive/engine-v0-design/` contains the 45 frozen, read-only V0.1 historical design essays (archived under Issue #13).
- **NEVER** edit files in `content/docs/archive/engine-v0-design/` or cite them as authoritative current API or capability status.
- Pull current engine facts exclusively from `architecture/registry/*.yaml`, `architecture/model/*.c4`, `architecture/generated/*.json`, `content/docs/engine/`, and `packages/engine/README.md`.

## Content Rules

- All examples and metrics must use rewritten synthetic/teaching data; NEVER commit raw annotations, credentials, private chat links, or production business data.
- `search.json` is built statically from MDX titles and body paragraphs—keep public content free of sensitive info.
- Keep `meta.json` ordering synchronized whenever adding, moving, or removing MDX pages.
