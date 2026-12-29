'use client';

import { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Lock, Search } from 'lucide-react';
import type { SSOTWireTypesData } from '../../lib/ssot';

export function WireTypesSummaryClient({
  data,
  defaultExpanded = true,
}: {
  data: SSOTWireTypesData;
  defaultExpanded?: boolean;
}) {
  const [query, setQuery] = useState('');
  const [kindFilter, setKindFilter] = useState<string>('all');
  const [expanded, setExpanded] = useState(defaultExpanded);

  const kinds = useMemo(
    () => Array.from(new Set(data.wireTypes.map((w) => w.kind))).sort(),
    [data.wireTypes],
  );

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return data.wireTypes.filter((w) => {
      if (kindFilter !== 'all' && w.kind !== kindFilter) return false;
      if (!q) return true;
      return (
        w.wireId.toLowerCase().includes(q) ||
        w.module.toLowerCase().includes(q) ||
        w.name.toLowerCase().includes(q) ||
        w.fields.some((f) => f.toLowerCase().includes(q))
      );
    });
  }, [data.wireTypes, kindFilter, query]);

  return (
    <div className="not-prose my-6 space-y-4">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-fd-border bg-fd-card px-4 py-3">
          <div className="text-[11px] text-fd-muted-foreground">冻结线协议类型总数</div>
          <div className="mt-1 font-mono text-xl font-semibold text-fd-foreground">
            {data.wireTypes.length}
          </div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card px-4 py-3">
          <div className="text-[11px] text-fd-muted-foreground">线协议包名前缀（INV-003）</div>
          <div className="mt-1 truncate font-mono text-sm font-semibold text-fd-foreground">
            {data.wirePackage}.*
          </div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card px-4 py-3">
          <div className="text-[11px] text-fd-muted-foreground">Schema / 引用前缀</div>
          <div className="mt-1 font-mono text-sm font-semibold text-fd-foreground">
            v{data.schemaVersion} · {data.objectRefPrefix}
          </div>
        </div>
        <div className="rounded-xl border border-fd-border bg-fd-card px-4 py-3">
          <div className="text-[11px] text-fd-muted-foreground">类型标签字段</div>
          <div className="mt-1 font-mono text-sm font-semibold text-fd-foreground">
            {data.typeTag}
          </div>
        </div>
      </div>

      <div className="overflow-hidden rounded-xl border border-fd-border bg-fd-card">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-fd-border bg-fd-muted/40 px-4 py-2.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-fd-foreground">
            <Lock className="size-3.5 text-amber-600 dark:text-amber-400" />
            <span>v1 持久化线协议白名单（{data.wireTypes.length} 项）</span>
          </div>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            aria-expanded={expanded}
            className="inline-flex items-center gap-1 rounded-md border border-fd-border bg-fd-background px-2.5 py-1 text-xs font-medium text-fd-foreground hover:bg-fd-accent/50"
          >
            {expanded ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
            {expanded ? '收起列表' : '展开全部'}
          </button>
        </div>

        <div className={expanded ? 'block' : 'hidden'}>
          <div className="flex flex-wrap items-center gap-2 border-b border-fd-border bg-fd-muted/20 px-4 py-2.5">
            <div className="relative min-w-[200px] flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-fd-muted-foreground" />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="筛选 wire ID、模块名或字段名…"
                className="w-full rounded-md border border-fd-border bg-fd-background py-1.5 pl-8 pr-3 text-xs text-fd-foreground placeholder:text-fd-muted-foreground"
              />
            </div>
            <div className="flex items-center gap-1">
              {['all', ...kinds].map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setKindFilter(k)}
                  className={`rounded-md border px-2 py-1 text-xs ${
                    kindFilter === k
                      ? 'border-fd-primary bg-fd-primary text-fd-primary-foreground'
                      : 'border-fd-border bg-fd-background text-fd-muted-foreground hover:text-fd-foreground'
                  }`}
                >
                  {k === 'all' ? '全部' : k}
                </button>
              ))}
            </div>
          </div>

          <div className="max-h-[420px] overflow-auto">
            <table className="w-full min-w-[640px] border-collapse text-left text-xs">
              <thead className="sticky top-0 bg-fd-muted/90 backdrop-blur">
                <tr className="border-b border-fd-border text-fd-muted-foreground">
                  <th className="px-3.5 py-2 font-medium">冻结 Wire ID</th>
                  <th className="px-3.5 py-2 font-medium">类型</th>
                  <th className="px-3.5 py-2 font-medium">当前 Python 模块</th>
                  <th className="px-3.5 py-2 font-medium">字段</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-fd-border">
                {visible.map((w) => (
                  <tr key={w.wireId} className="align-top hover:bg-fd-muted/20">
                    <td className="break-all px-3.5 py-2 font-mono text-[11px] font-medium text-fd-foreground">
                      {w.wireId}
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-2">
                      <span className="rounded border border-fd-border bg-fd-background px-1.5 py-0.5 text-[10px] text-fd-muted-foreground">
                        {w.kind}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-2 font-mono text-[11px] text-fd-muted-foreground">
                      {w.module}
                    </td>
                    <td className="px-3.5 py-2 font-mono text-[10px] text-fd-muted-foreground">
                      {w.fields.length > 0 ? w.fields.join(', ') : '—'}
                    </td>
                  </tr>
                ))}
                {visible.length === 0 ? (
                  <tr>
                    <td colSpan={4} className="px-4 py-8 text-center text-fd-muted-foreground">
                      没有匹配的线协议类型。
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
          <div className="border-t border-fd-border bg-fd-muted/20 px-4 py-2 text-[11px] text-fd-muted-foreground">
            允许内建类型：{data.allowedBuiltinTypes.join(', ')} · 外部白名单：{data.externalTypes.join(', ')}
          </div>
        </div>
      </div>
    </div>
  );
}
