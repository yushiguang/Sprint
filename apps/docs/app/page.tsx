import { Article, HandbookLayout } from './handbook';
import { source } from '../lib/source';

export default function Home() {
  const introduction = source.getPage([]);
  if (!introduction) throw new Error('Missing content/docs/index.mdx');

  return (
    <HandbookLayout home>
      <Article page={introduction} />
    </HandbookLayout>
  );
}
