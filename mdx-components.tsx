import components from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';

export function useMDXComponents(overrides?: MDXComponents) {
  return { ...components, ...overrides } satisfies MDXComponents;
}
