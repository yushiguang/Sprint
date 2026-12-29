import components from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';
import { ArchitectureExplorerCard, LikeC4Embed } from './components/likec4-embed';

export function useMDXComponents(overrides?: MDXComponents) {
  return {
    ...components,
    LikeC4Embed,
    ArchitectureExplorerCard,
    ...overrides,
  } satisfies MDXComponents;
}
