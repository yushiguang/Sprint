import { DocsBody, DocsPage, DocsTitle, DocsDescription } from 'fumadocs-ui/layouts/docs/page';
import { notFound } from 'next/navigation';
import { source } from '../../../lib/source';
import { useMDXComponents as getComponents } from '../../../mdx-components';

type Props = { params: Promise<{ slug?: string[] }> };

export function generateStaticParams() {
  return source.generateParams();
}

async function resolvePage({ params }: Props) {
  return source.getPage((await params).slug) ?? notFound();
}

export async function generateMetadata(props: Props) {
  const { data } = await resolvePage(props);
  return { title: data.title, description: data.description };
}

export default async function Page(props: Props) {
  const { data } = await resolvePage(props);
  const Content = data.body;
  return (
    <DocsPage toc={data.toc}>
      <DocsTitle>{data.title}</DocsTitle>
      <DocsDescription>{data.description}</DocsDescription>
      <DocsBody><Content components={getComponents()} /></DocsBody>
    </DocsPage>
  );
}
