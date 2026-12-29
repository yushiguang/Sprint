import components from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';
import { ArchitectureExplorerCard, LikeC4Embed } from './components/likec4-embed';
import {
  ApiReference,
  CapabilitiesMatrix,
  InvariantsCatalog,
  ModulesDirectory,
  WireTypesSummary,
} from './components/ssot';

export function useMDXComponents(overrides?: MDXComponents) {
  return {
    ...components,
    LikeC4Embed,
    ArchitectureExplorerCard,
    ModulesDirectory,
    CapabilitiesMatrix,
    InvariantsCatalog,
    ApiReference,
    WireTypesSummary,
    ...overrides,
  } satisfies MDXComponents;
}
