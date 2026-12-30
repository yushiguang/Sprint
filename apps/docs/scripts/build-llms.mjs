import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse as parseYaml } from 'yaml';

const docsRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repoRoot = resolve(docsRoot, '../..');
const outDir = resolve(docsRoot, 'out');
const contentRoot = resolve(docsRoot, 'content/docs');
const base = (process.env.NEXT_PUBLIC_BASE_PATH ?? '').replace(/\/+$/, '');

function readJson(rel) {
  return JSON.parse(readFileSync(resolve(repoRoot, rel), 'utf8'));
}

function readYaml(rel) {
  return parseYaml(readFileSync(resolve(repoRoot, rel), 'utf8'));
}

function parseFrontmatter(raw) {
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/);
  if (!match) {
    return { title: '', description: '', body: raw.trim() };
  }
  const data = parseYaml(match[1]) ?? {};
  return {
    title: typeof data.title === 'string' ? data.title.trim() : '',
    description: typeof data.description === 'string' ? data.description.trim() : '',
    body: match[2].trim(),
  };
}

function getOrderedMdxEntries(dirRel, urlPrefix) {
  const dir = resolve(contentRoot, dirRel);
  if (!existsSync(dir)) return [];

  const metaPath = resolve(dir, 'meta.json');
  const meta = existsSync(metaPath) ? JSON.parse(readFileSync(metaPath, 'utf8')) : null;
  const discovered = readdirSync(dir)
    .filter((name) => name.endsWith('.mdx'))
    .map((name) => name.replace(/\.mdx$/, ''));

  const orderedSlugs = [];
  const seen = new Set();
  for (const slug of meta?.pages ?? []) {
    if (discovered.includes(slug) && !seen.has(slug)) {
      orderedSlugs.push(slug);
      seen.add(slug);
    }
  }
  for (const slug of discovered.sort()) {
    if (!seen.has(slug)) {
      orderedSlugs.push(slug);
      seen.add(slug);
    }
  }

  return orderedSlugs.map((slug) => {
    const raw = readFileSync(resolve(dir, `${slug}.mdx`), 'utf8');
    const parsed = parseFrontmatter(raw);
    const url = slug === 'index' ? `${base}${urlPrefix}/` : `${base}${urlPrefix}/${slug}/`;
    return { slug, url, ...parsed };
  });
}

function stripMdxForPlainMarkdown(body) {
  const replacements = new Map([
    ['ModulesDirectory', '> [已展开于下方 SSOT 章节：7 大核心领域与模块边界]'],
    ['CapabilitiesMatrix', '> [已展开于下方 SSOT 章节：能力状态矩阵 CAP-001..CAP-013]'],
    ['InvariantsCatalog', '> [已展开于下方 SSOT 章节：硬不变量目录 INV-001..INV-015]'],
    ['ApiReference', '> [已展开于下方 SSOT 章节：公共 API 导出快照]'],
    ['WireTypesSummary', '> [已展开于下方 SSOT 章节：Schema v2 持久化线协议摘要]'],
    ['ArchitectureExplorerCard', `> 全屏交互式架构浏览器：\`${base}/architecture/\``],
  ]);

  let out = body;
  // Replace self-closing SSOT/LikeC4 tags with readable references.
  out = out.replace(/<([A-Z][A-Za-z0-9]*)\b[^>]*\/>/g, (full, tag) => {
    if (replacements.has(tag)) return replacements.get(tag);
    if (tag === 'LikeC4Embed') {
      const viewMatch = full.match(/viewId="([^"]+)"/);
      const viewId = viewMatch ? viewMatch[1] : 'index';
      return `> 交互式 LikeC4 架构图 \`${viewId}\`：\`${base}/architecture/#/view/${viewId}/\``;
    }
    return '';
  });
  // Unwrap simple container JSX tags while preserving inner Markdown prose.
  out = out.replace(/<Callout\b[^>]*title="([^"]*)"[^>]*>([\s\S]*?)<\/Callout>/g, (_, title, inner) => {
    const lines = inner.trim().split('\n').map((l) => `> ${l}`.trimEnd());
    return `> **${title}**\n${lines.join('\n')}`;
  });
  out = out.replace(/<\/?(?:Cards|Card|Callout|Steps|Step|Tabs|Tab)\b[^>]*>/g, '');
  // Collapse excessive blank lines.
  return out.replace(/\n{3,}/g, '\n\n').trim();
}

function buildLlmsTxt({ enginePages, handbooks, archPage, summary }) {
  const lines = [
    '# Sprint · 分类系统工程手册与 sprint-engine 文档',
    '',
    `> 面向人类研发与 AI Agent 的单一真值源（Layered SSOT）技术文档。覆盖 \`sprint-engine\`（Python 3.12、DSPy 3.5.1、GEPA 0.1.4）的 ${summary.module_count} 大领域（${summary.file_count} 文件）、${summary.invariant_count} 条硬不变量、${summary.capability_count} 项能力、${summary.top_level_export_count} 个顶层公共导出以及分类系统方法论手册。`,
    '',
    `- 完整上下文（不含历史档案）：[${base}/llms-full.txt](${base}/llms-full.txt)`,
    '',
    '## 引擎权威文档（Living Engine Docs）',
    '',
  ];

  for (const page of enginePages) {
    const desc = page.description ? `: ${page.description}` : '';
    lines.push(`- [${page.title || page.slug}](${page.url})${desc}`);
  }

  lines.push('', '## 交互式架构视图（LikeC4 Architecture-as-Code）', '');
  if (archPage) {
    lines.push(`- [${archPage.title || '交互式架构浏览器'}](${base}/docs/architecture/): ${archPage.description || '嵌入式 L1/L2 架构图与核心动态流程'}`);
  }
  lines.push(`- [独立全屏架构浏览器（LikeC4 SPA）](${base}/architecture/): 支持缩放、拖拽、层级钻取、关系追踪与流程图/时序图切换`);

  lines.push('', '## 方法论与工程手册', '');
  for (const item of handbooks) {
    lines.push(`- [${item.title}](${item.url}): ${item.description}`);
  }

  lines.push(
    '',
    '## 历史档案（只读冻结，勿作为当前 API 真值）',
    '',
    `- [V0.1 历史设计方案（已冻结）](${base}/docs/archive/engine-v0-design/architecture/): 早期设计阶段文章（含旧示例包名 \`classification_engine\`），不再随代码更新。请勿将其内容作为当前 \`sprint.engine\` 接口或能力状态依据。`,
    '',
  );

  return lines.join('\n');
}

function buildSsotMarkdown({
  agentIndex,
  modulesYaml,
  invariantsYaml,
  capabilitiesYaml,
  apiSnapshot,
  wireTypes,
}) {
  const lines = ['## 权威 SSOT 数据快照', ''];
  lines.push(
    `来源：\`architecture/generated/{agent-index,api-snapshot,wire-types-v1}.json\` 与 \`architecture/registry/{modules,invariants,capabilities}.yaml\`。`,
    '',
  );

  // 1. Modules (7 domains)
  const descById = new Map(modulesYaml.modules.map((m) => [m.id, m.description.trim()]));
  lines.push('### 7 大核心领域（Modules）', '');
  for (const [id, mod] of Object.entries(agentIndex.modules).sort(([a], [b]) => a.localeCompare(b))) {
    const deps = mod.allowed_dependencies.length ? mod.allowed_dependencies.join(', ') : '无（底层）';
    lines.push(`- **\`${id}\` — ${mod.name}**（layer: \`${mod.layer}\`，likec4: \`${mod.likec4_id}\`，文件数: ${mod.paths.length}）`);
    lines.push(`  - 职责：${descById.get(id) ?? ''}`);
    lines.push(`  - 允许依赖：${deps}`);
    if (mod.public_modules.length) lines.push(`  - 公共子模块：${mod.public_modules.map((m) => `\`${m}\``).join(', ')}`);
  }
  lines.push('');

  // 2. Capabilities (CAP-001..CAP-013)
  lines.push(`### 能力状态矩阵（${capabilitiesYaml.capabilities.length} 项）`, '');
  for (const cap of capabilitiesYaml.capabilities) {
    lines.push(`- **${cap.id}** [\`${cap.status}\`] ${cap.name}（领域：${cap.module_ids.join(', ')}）`);
    lines.push(`  - ${cap.notes.trim()}`);
  }
  lines.push('');

  // 3. Invariants (INV-001..INV-015)
  lines.push(`### 硬不变量目录（${invariantsYaml.invariants.length} 条）`, '');
  for (const inv of invariantsYaml.invariants) {
    lines.push(`- **${inv.id}** [\`${inv.severity}\` / \`${inv.enforcement_type}\`] ${inv.title}`);
    lines.push(`  - 约束：${inv.statement.trim()}`);
    lines.push(`  - 动机：${inv.rationale.trim()}`);
    lines.push(`  - 领域：${inv.affected_modules.join(', ')}`);
  }
  lines.push('');

  // 4. Public API snapshot (27 top-level + 15 submodules)
  const submoduleNames = Object.keys(apiSnapshot.submodules).sort();
  lines.push(
    `### 公共 API 快照（${apiSnapshot.package}：${apiSnapshot.exports.length} 顶层导出 + ${submoduleNames.length} 公共子模块）`,
    '',
    '顶层导出：' + apiSnapshot.exports.map((e) => `\`${e}\``).join(', '),
    '',
  );
  for (const name of apiSnapshot.exports) {
    const sym = apiSnapshot.public_symbols[name];
    if (!sym) continue;
    const summary = (sym.summary ?? '').trim();
    const sig = sym.signature ? `${name}${sym.signature}` : name;
    lines.push(`- \`${sym.kind}\` **\`${sig}\`** (\`${sym.canonical_path}\`)${summary ? ` — ${summary}` : ''}`);
  }
  lines.push('', '公共子模块：', '');
  for (const modName of submoduleNames) {
    const mod = apiSnapshot.submodules[modName];
    lines.push(`- \`${modName}\`（${mod.exports.length} exports）：${mod.exports.map((e) => `\`${e}\``).join(', ')}`);
  }
  lines.push('');

  // 5. Wire types summary (Schema v2 per ADR-0002)
  const wireIds = Object.keys(wireTypes.wire_types).sort();
  lines.push(
    `### Schema v${wireTypes.schema_version} 持久化线协议冻结清单（INV-003，共 ${wireIds.length} 项）`,
    '',
    `- 冻结包前缀：\`${wireTypes.wire_package}.*\``,
    `- Schema 版本：\`${wireTypes.schema_version}\`，对象引用前缀：\`${wireTypes.object_ref_prefix}\`，类型标签：\`${wireTypes.type_tag}\``,
    `- 允许内建类型（${wireTypes.allowed_builtin_types.length}）：${wireTypes.allowed_builtin_types.map((t) => `\`${t}\``).join(', ')}`,
    `- 外部白名单：${wireTypes.external_types.map((t) => `\`${t}\``).join(', ')}`,
    '',
  );

  return lines.join('\n');
}

const agentIndex = readJson('architecture/generated/agent-index.json');
const apiSnapshot = readJson('architecture/generated/api-snapshot.json');
const wireTypes = readJson('architecture/generated/wire-types-v1.json');
const modulesYaml = readYaml('architecture/registry/modules.yaml');
const invariantsYaml = readYaml('architecture/registry/invariants.yaml');
const capabilitiesYaml = readYaml('architecture/registry/capabilities.yaml');

const enginePages = getOrderedMdxEntries('engine', '/docs/engine');
const archPath = resolve(contentRoot, 'architecture.mdx');
const archPage = existsSync(archPath) ? parseFrontmatter(readFileSync(archPath, 'utf8')) : null;

const handbookDefs = [
  { dir: 'foundations', url: `${base}/docs/foundations/search/`, title: '模型与优化基础', description: '离散搜索、梯度与解码、分层蒸馏与 BERT 分类。' },
  { dir: 'semantics', url: `${base}/docs/semantics/slices/`, title: '语义与业务规则', description: '语义切片、边界定义、多意图与规则归纳。' },
  { dir: 'optimization', url: `${base}/docs/optimization/methods/`, title: 'GEPA 与提示词优化', description: 'DSPy 分类器、GEPA 搜索机理、父代抽样与离线实验。' },
  { dir: 'operations', url: `${base}/docs/operations/metrics/`, title: '评测、灰度与反馈', description: '混淆矩阵、灰度分流、模型退化与数据漂移治理。' },
  { dir: 'reference', url: `${base}/docs/reference/`, title: '术语与文献', description: '全书共享术语、符号约定与参考文献。' },
];

mkdirSync(outDir, { recursive: true });

const llmsTxt = buildLlmsTxt({
  enginePages,
  handbooks: handbookDefs,
  archPage,
  summary: agentIndex.summary,
});

const fullParts = [
  '# Sprint · sprint-engine 权威上下文（llms-full.txt）',
  '',
  `> 本文件由 \`apps/docs/scripts/build-llms.mjs\` 在静态构建时从权威 SSOT 与 \`content/docs/engine/\` 自动生成。`,
  `> 严格**排除**了 \`content/docs/archive/engine-v0-design/\` 中的历史 V0.1 设计档案，避免向外部模型提供过时 API。`,
  '',
];

for (const page of enginePages) {
  fullParts.push('---', '', `## ${page.title || page.slug}`, '');
  fullParts.push(`URL: \`${page.url}\``, '');
  if (page.description) fullParts.push(`> ${page.description}`, '');
  fullParts.push(stripMdxForPlainMarkdown(page.body), '');
}

fullParts.push(
  '---',
  '',
  buildSsotMarkdown({
    agentIndex,
    modulesYaml,
    invariantsYaml,
    capabilitiesYaml,
    apiSnapshot,
    wireTypes,
  }),
);

writeFileSync(resolve(outDir, 'llms.txt'), llmsTxt, 'utf8');
writeFileSync(resolve(outDir, 'llms-full.txt'), fullParts.join('\n'), 'utf8');

console.log(
  `Generated out/llms.txt (${Buffer.byteLength(llmsTxt)} B) and out/llms-full.txt (${Buffer.byteLength(fullParts.join('\n'))} B) from ${enginePages.length} living engine docs (frozen archive excluded).`,
);
