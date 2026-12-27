import { globSync, readFileSync, existsSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { parse } from 'parse5';

const base = process.env.NEXT_PUBLIC_BASE_PATH ?? '';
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

const index = JSON.parse(readFileSync('out/search.json', 'utf8'));
for (const section of index) links.push({ page: 'search.json', url: base + section.url });
const articles = globSync('**/*.mdx', { cwd: 'content/docs' });
const home = `${base}/`;
const homeLinks = new Set(links.filter((l) => l.page === home && l.tag === 'a').map((l) => l.url));
for (const path of [home, `${base}/docs/`]) {
  assert(pages.get(path)?.has('nd-page-panel'), `Missing Spacious introduction: ${path}`);
  assert(pages.get(path).has('nd-page'), `Missing article: ${path}`);
}
for (const section of index.filter((s) => s.url.startsWith('/docs/#'))) {
  assert(pages.get(home).has(section.url.split('#')[1]), `Missing introduction section: ${section.url}`);
}
for (const article of articles) {
  const url = `/docs/${article.replace(/(^|\/)index\.mdx$/, '$1').replace(/\.mdx$/, '/')}`;
  assert(pages.has(base + url), `Not exported: ${article}`);
  assert(index.some((s) => s.url === url), `Not searchable: ${article}`);
  assert(homeLinks.has(article === 'index.mdx' ? home : base + url), `Not in navigation: ${article}`);
}

for (const { page, url, tag, rel } of links) {
  const target = new URL(url, `${origin}/${page.replace(/^\//, '')}`);
  if (target.origin !== origin || rel === 'preconnect') continue;
  const path = decodeURIComponent(target.pathname);
  assert(path.startsWith(`${base}/`), `Wrong base path: ${page} → ${url} (${tag} ${rel})`);
  if (pages.has(path)) {
    if (target.hash) assert(pages.get(path).has(decodeURIComponent(target.hash.slice(1))), `Broken anchor: ${page} → ${url}`);
  } else {
    assert(!path.endsWith('/') && existsSync(`out${path.slice(base.length)}`), `Missing asset: ${page} → ${url}`);
  }
}
assert(formulas > 0, 'No rendered equations');
console.log(`Validated ${articles.length} articles, ${index.length} search entries, ${formulas} equations and ${links.length} link/asset references.`);
