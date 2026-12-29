'use client';

import { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Search } from 'lucide-react';
import type { ApiSymbol, SSOTApiData } from '../../lib/ssot';

const KIND_STYLES: Record<ApiSymbol['kind'], string> = {
  class: 'border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300',
  function: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  attribute: 'border-zinc-500/30 bg-zinc-500/10 text-zinc-700 dark:text-zinc-300',
};

function SymbolCard({ symbol }: { symbol: ApiSymbol }) {
  const [open, setOpen] = useState(false);
  const fieldEntries = Object.entries(symbol.fields);
  const methodEntries = Object.entries(symbol.methods).filter(([m]) => m !== '__init__');
  const hasDetails =
    fieldEntries.length > 0 ||
    methodEntries.length > 0 ||
    Boolean(symbol.signature) ||
    Boolean(symbol.value);

  return (
    <div className="overflow-hidden rounded-lg border border-fd-border bg-fd-card">
      <div className="flex flex-wrap items-start justify-between gap-2 px-3.5 py-2.5">
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span
              className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${KIND_STYLES[symbol.kind]}`}
            >
              {symbol.isDataclass ? 'dataclass' : symbol.isEnum ? 'enum' : symbol.kind}
            </span>
            <code className="text-xs font-semibold text-fd-foreground">{symbol.name}</code>
            <code className="text-[11px] text-fd-muted-foreground">{symbol.scope}</code>
            {symbol.bases.length > 0 ? (
              <span className="text-[11px] text-fd-muted-foreground">
                ({symbol.bases.join(', ')})
              </span>
            ) : null}
          </div>
          {symbol.summary ? (
            <p className="text-xs leading-relaxed text-fd-muted-foreground">{symbol.summary}</p>
          ) : null}
        </div>
        {hasDetails ? (
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            aria-expanded={open}
            className="inline-flex shrink-0 items-center gap-1 rounded border border-fd-border bg-fd-background px-2 py-0.5 text-[11px] text-fd-muted-foreground hover:text-fd-foreground"
          >
            {open ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
            详情
          </button>
        ) : null}
      </div>

      {hasDetails ? (
        <div
          className={`${open ? 'block' : 'hidden'} space-y-2 border-t border-fd-border bg-fd-muted/20 px-3.5 py-2.5 text-[11px]`}
        >
          {symbol.signature ? (
            <pre className="overflow-x-auto rounded border border-fd-border bg-fd-background p-2 font-mono text-[11px] text-fd-foreground">
              {symbol.name}
              {symbol.signature}
            </pre>
          ) : null}
          {symbol.value !== undefined && symbol.value !== null ? (
            <div className="font-mono text-fd-foreground/85">
              值：<code className="rounded bg-fd-background px-1 py-0.5">{symbol.value}</code>
            </div>
          ) : null}
          {fieldEntries.length > 0 ? (
            <div className="space-y-1">
              <div className="font-medium text-fd-foreground/80">字段（{fieldEntries.length}）</div>
              <div className="grid gap-1 sm:grid-cols-2">
                {fieldEntries.map(([fname, f]) => (
                  <div
                    key={fname}
                    className="rounded border border-fd-border/70 bg-fd-background px-2 py-1 font-mono"
                  >
                    <span className="text-fd-foreground">{fname}</span>
                    {f.annotation ? (
                      <span className="text-fd-muted-foreground">: {f.annotation}</span>
                    ) : null}
                    {f.default !== null ? (
                      <span className="text-sky-700 dark:text-sky-300"> = {f.default}</span>
                    ) : null}
                  </div>
                ))}
              </div>
            </div>
          ) : null}
          {methodEntries.length > 0 ? (
            <div className="space-y-1">
              <div className="font-medium text-fd-foreground/80">方法（{methodEntries.length}）</div>
              <div className="space-y-1">
                {methodEntries.map(([mname, m]) => (
                  <div
                    key={mname}
                    className="rounded border border-fd-border/70 bg-fd-background px-2 py-1.5"
                  >
                    <div className="overflow-x-auto font-mono text-fd-foreground">
                      {mname}
                      {m.signature}
                    </div>
                    {m.summary ? (
                      <div className="mt-0.5 text-fd-muted-foreground">{m.summary}</div>
                    ) : null}
                  </div>
                ))}
              </div>
            </div>
          ) : null}
          <div className="font-mono text-[10px] text-fd-muted-foreground">
            来源：{symbol.sourcePath}
          </div>
        </div>
      ) : null}
    </div>
  );
}

export function ApiReferenceClient({
  data,
  defaultScope = 'all',
}: {
  data: SSOTApiData;
  defaultScope?: 'all' | 'top-level' | 'submodules';
}) {
  const [query, setQuery] = useState('');
  const [moduleFilter, setModuleFilter] = useState<string>(
    defaultScope === 'top-level' ? data.packageName : 'all',
  );

  const allSymbols = useMemo(() => {
    const items: ApiSymbol[] = [...data.topLevelSymbols];
    for (const mod of data.submodules) {
      items.push(...mod.symbols);
    }
    return items;
  }, [data]);

  const moduleOptions = useMemo(() => {
    return [data.packageName, ...data.submodules.map((m) => m.name)];
  }, [data]);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return allSymbols.filter((sym) => {
      if (defaultScope === 'submodules' && sym.scope === data.packageName) return false;
      if (moduleFilter !== 'all' && sym.scope !== moduleFilter) return false;
      if (!q) return true;
      return (
        sym.name.toLowerCase().includes(q) ||
        sym.scope.toLowerCase().includes(q) ||
        sym.summary.toLowerCase().includes(q) ||
        sym.canonicalPath.toLowerCase().includes(q)
      );
    });
  }, [allSymbols, data.packageName, defaultScope, moduleFilter, query]);

  return (
    <div className="not-prose my-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-fd-border bg-fd-muted/30 px-4 py-3">
        <div className="relative min-w-[220px] flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-fd-muted-foreground" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索类名、函数名、模块或 docstring…"
            className="w-full rounded-md border border-fd-border bg-fd-background py-1.5 pl-8 pr-3 text-xs text-fd-foreground placeholder:text-fd-muted-foreground"
          />
        </div>

        <label className="flex items-center gap-2 text-xs text-fd-muted-foreground">
          <span>模块</span>
          <select
            value={moduleFilter}
            onChange={(e) => setModuleFilter(e.target.value)}
            className="max-w-[240px] rounded-md border border-fd-border bg-fd-background px-2 py-1.5 text-xs text-fd-foreground"
          >
            <option value="all">全部（顶层 {data.topLevelExports.length} + {data.submodules.length} 子模块）</option>
            {moduleOptions.map((mod) => (
              <option key={mod} value={mod}>
                {mod === data.packageName
                  ? `${mod}（顶层 ${data.topLevelExports.length}）`
                  : mod}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="text-xs text-fd-muted-foreground">
        显示 {visible.length} 个公共符号（来源：<code>architecture/generated/api-snapshot.json</code>，Griffe 自动提取）
      </div>

      <div className="space-y-2">
        {visible.map((sym) => (
          <SymbolCard key={`${sym.scope}:${sym.name}`} symbol={sym} />
        ))}
        {visible.length === 0 ? (
          <div className="rounded-xl border border-fd-border bg-fd-card px-4 py-8 text-center text-xs text-fd-muted-foreground">
            未找到匹配的公共 API 符号。
          </div>
        ) : null}
      </div>
    </div>
  );
}
