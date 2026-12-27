import { defineConfig } from 'fumadocs-mdx/config';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  mdxOptions: {
    remarkPlugins: [remarkMath],
    // Render display math before the syntax highlighter sees language-math.
    rehypePlugins: (plugins) => [rehypeKatex, ...plugins],
  },
});
