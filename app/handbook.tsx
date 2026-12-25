import { DocsLayout } from 'fumadocs-ui/layouts/spacious';
import { DocsBody, DocsDescription, DocsPage, DocsTitle } from 'fumadocs-ui/layouts/spacious/page';
import { Waypoints } from 'lucide-react';
import type { ReactNode } from 'react';
import { source } from '../lib/source';
import { useMDXComponents as getComponents } from '../mdx-components';

export function HandbookLayout({ children, home = false }: { children: ReactNode; home?: boolean }) {
  const tree = source.getPageTree();
  // The introduction is also served at /. Match that URL for the active item and pagination.
  const navigation = home ? {
    ...tree,
    children: tree.children.map((node) =>
      node.type === 'page' && node.url === '/docs' ? { ...node, url: '/' } : node
    ),
  } : tree;
  return (
    <DocsLayout
      tree={navigation}
      sidebar={{ defaultOpenLevel: 1 }}
      nav={{ title: <><Waypoints size={20} /> 分类系统工程手册</> }}
    >
      {children}
    </DocsLayout>
  );
}

export function Article({ page }: { page: NonNullable<ReturnType<typeof source.getPage>> }) {
  const { body: Content, title, description, toc } = page.data;
  return (
    <DocsPage toc={toc}>
      <DocsTitle>{title}</DocsTitle>
      <DocsDescription className="mb-2">{description}</DocsDescription>
      <DocsBody><Content components={getComponents()} /></DocsBody>
    </DocsPage>
  );
}
