import { notFound } from 'next/navigation';
import { source } from '../../../lib/source';
import { Article } from '../../handbook';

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
  return <Article page={await resolvePage(props)} />;
}
