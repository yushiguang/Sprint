import { DocsLayout } from 'fumadocs-ui/layouts/docs';
import { Waypoints } from 'lucide-react';
import type { ReactNode } from 'react';
import { source } from '../../lib/source';

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <DocsLayout
      tree={source.getPageTree()}
      nav={{ title: <><Waypoints size={20} className="text-fd-primary" /> 分类系统工程手册</> }}
    >
      {children}
    </DocsLayout>
  );
}
