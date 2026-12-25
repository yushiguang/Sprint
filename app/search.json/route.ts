import { source } from '../../lib/source';

export const dynamic = 'force-static';

export function GET() {
  const sections = source.getPages().flatMap(({ url, data }) => {
    const { headings, contents } = data.structuredData;
    return [{ id: '', content: '' }, ...headings].map(({ id, content }) => ({
      url: `${url}/${id ? `#${id}` : ''}`,
      title: [data.title, content].filter(Boolean).join(' · '),
      text: contents
        .filter((item) => (item.heading ?? '') === id)
        .map((item) => item.content)
        .join('\n'),
    }));
  });
  return Response.json(sections);
}
