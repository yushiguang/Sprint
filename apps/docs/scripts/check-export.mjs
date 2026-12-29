import { globSync, readFileSync, existsSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { parse } from 'parse5';

const base = (process.env.NEXT_PUBLIC_BASE_PATH ?? '').replace(/\/+$/, '');
const explorerPath = `${base}/architecture/`;
const webcomponentFile = 'out/likec4-views.js';
const origin = 'https://example.invalid';
const pages = new Map();
const links = [];
let formulas = 0;

function inspect(node, page, ids) {
  if (node.attrs) {
    const attrs = Object.fromEntries(node.attrs.map(({ name, value }) => [name, value]));
    if (attrs.id) ids.add(attrs.id);
    const classes = attrs.class?.split(' ') ?? [];
    if (classes.includes('katex')) formulas++;
    assert(!classes.includes('katex-error'), `KaTeX: ${page} ${attrs.title}`);
    for (const url of [attrs.href, attrs.src]) {
      if (url) links.push({ page, url, tag: node.tagName, rel: attrs.rel });
    }
  }
  for (const child of node.childNodes ?? []) inspect(child, page, ids);
}

for (const file of globSync('**/index.html', { cwd: 'out' })) {
  const page = `${base}/${file.replace(/index\.html$/, '')}`;
  const ids = new Set();
  inspect(parse(readFileSync(`out/${file}`, 'utf8')), page, ids);
  pages.set(page, ids);
}

// Verify standalone LikeC4 Architecture Explorer and embedded WebComponent bundle.
assert(existsSync('out/architecture/index.html'), 'Missing LikeC4 explorer: out/architecture/index.html');
assert(pages.get(explorerPath)?.has('likec4-root'), `Missing LikeC4 mount node: ${explorerPath}`);
assert(existsSync(webcomponentFile), `Missing LikeC4 webcomponent bundle: ${webcomponentFile}`);
assert(readFileSync(webcomponentFile).byteLength > 0, `Empty LikeC4 webcomponent bundle: ${webcomponentFile}`);

// Verify static LLM index files exist and are non-empty.
for (const llmsFile of ['out/llms.txt', 'out/llms-full.txt']) {
  assert(existsSync(llmsFile), `Missing LLM index file: ${llmsFile}`);
  assert(readFileSync(llmsFile, 'utf8').trim().length > 0, `Empty LLM index file: ${llmsFile}`);
}

const index = JSON.parse(readFileSync('out/search.json', 'utf8'));
for (const section of index) links.push({ page: 'search.json', url: base + section.url });
const articles = globSync('**/*.mdx', { cwd: 'content/docs' });
const home = `${base}/`;
const homeLinks = new Set(links.filter((l) => l.page === home && l.tag === 'a').map((l) => l.url));
// Fumadocs renders nested folders beyond defaultOpenLevel collapsed on /, so also collect
// sidebar links from an active page inside the frozen archive folder.
const archiveEntry = `${base}/docs/archive/engine-v0-design/architecture/`;
const archiveLinks = new Set(links.filter((l) => l.page === archiveEntry && l.tag === 'a').map((l) => l.url));
for (const path of [home, `${base}/docs/`]) {
  assert(pages.get(path)?.has('nd-page-panel'), `Missing Spacious introduction: ${path}`);
  assert(pages.get(path).has('nd-page'), `Missing article: ${path}`);
}
for (const section of index.filter((s) => s.url.startsWith('/docs/#'))) {
  assert(pages.get(home).has(section.url.split('#')[1]), `Missing introduction section: ${section.url}`);
}
for (const article of articles) {
  const url = `/docs/${article.replace(/(^|\/)index\.mdx$/, '$1').replace(/\.mdx$/, '/')}`;
  const fullUrl = article === 'index.mdx' ? home : base + url;
  assert(pages.has(base + url), `Not exported: ${article}`);
  assert(index.some((s) => s.url === url), `Not searchable: ${article}`);
  const isArchivedChild = article.startsWith('archive/engine-v0-design/');
  assert(
    isArchivedChild ? archiveLinks.has(fullUrl) : homeLinks.has(fullUrl),
    `Not in navigation: ${article}`,
  );
}

for (const { page, url, tag, rel } of links) {
  const target = new URL(url, `${origin}/${page.replace(/^\//, '')}`);
  if (target.origin !== origin || rel === 'preconnect') continue;
  const path = decodeURIComponent(target.pathname);
  assert(path.startsWith(`${base}/`), `Wrong base path: ${page} → ${url} (${tag} ${rel})`);
  if (pages.has(path)) {
    const isExplorerHashRoute = path === explorerPath && target.hash.startsWith('#/');
    if (target.hash && !isExplorerHashRoute) {
      assert(pages.get(path).has(decodeURIComponent(target.hash.slice(1))), `Broken anchor: ${page} → ${url}`);
    }
  } else {
    assert(!path.endsWith('/') && existsSync(`out${path.slice(base.length)}`), `Missing asset: ${page} → ${url}`);
  }
}
assert(formulas > 0, 'No rendered equations');
console.log(`Validated ${articles.length} articles, ${index.length} search entries, ${formulas} equations, LikeC4 explorer (${explorerPath}) and ${links.length} link/asset references.`);
