'use client';

import { useMemo, useState } from 'react';
import { ArrowUpRight, ChevronDown, ChevronRight, FileCode2 } from 'lucide-react';
import type { ModuleLayer, SSOTModule } from '../../lib/ssot';

const basePath = (process.env.NEXT_PUBLIC_BASE_PATH ?? '').replace(/\/+$/, '');

const LAYER_LABELS: Record<ModuleLayer, string> = {
  foundation: '基础层 foundation',
  runtime: '运行时 runtime',
  domain: '领域层 domain',
  integration: '集成层 integration',
  workflow: '编排层 workflow',
};

const LAYER_STYLES: Record<ModuleLayer, string> = {
  foundation: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  runtime: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  domain: 'border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300',
  integration: 'border-purple-500/30 bg-purple-500/10 text-purple-700 dark:text-purple-300',
  workflow: 'border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300',
};

const L3_VIEWS = new Set(['storage', 'diagnostics', 'optimization', 'engine']);

export function ModulesDirectoryClient({
  modules,
  defaultLayer = 'all',
}: {
  modules: SSOTModule[];
  defaultLayer?: 'all' | ModuleLayer;
}) {
  const [layer, setLayer] = useState<'all' | ModuleLayer>(defaultLayer);
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());

  const totalFiles = useMemo(
    () => modules.reduce((acc, m) => acc + m.paths.length, 0),
    [modules],
  );

  const visible = useMemo(
    () => (layer === 'all' ? modules : modules.filter((m) => m.layer === layer)),
    [modules, layer],
  );

  const toggle = (id: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const layerOptions: Array<'all' | ModuleLayer> = [
    'all',
    'foundation',
    'runtime',
    'domain',
    'integration',
    'workflow',
  ];

  return (
    <div className="not-prose my-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-fd-border bg-fd-muted/30 px-4 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {layerOptions.map((opt) => (
            <button
              key={opt}
              type="button"
              onClick={() => setLayer(opt)}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                layer === opt
                  ? 'border-fd-primary bg-fd-primary text-fd-primary-foreground'
                  : 'border-fd-border bg-fd-background text-fd-muted-foreground hover:text-fd-foreground'
              }`}
            >
              {opt === 'all' ? `全部（${modules.length}）` : opt}
            </button>
          ))}
        </div>
        <div className="text-xs text-fd-muted-foreground">
          共 {modules.length} 个领域 · {totalFiles} 个源码文件
        </div>
      </div>

      <div className="space-y-3">
        {visible.map((mod) => {
          const isOpen = expanded.has(mod.id);
          const viewId = L3_VIEWS.has(mod.id) ? `domain_${mod.id}` : 'engine_domains';
          const viewHref = `${basePath}/architecture/#/view/${viewId}/`;

          return (
            <div
              key={mod.id}
              className="overflow-hidden rounded-xl border border-fd-border bg-fd-card"
            >
              <div className="flex flex-wrap items-start justify-between gap-3 px-4 py-3.5">
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <code className="rounded bg-fd-muted px-2 py-0.5 text-sm font-semibold text-fd-foreground">
                      {mod.id}
                    </code>
                    <span className="text-sm font-semibold text-fd-foreground">{mod.name}</span>
                    <span
                      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${LAYER_STYLES[mod.layer]}`}
                    >
                      {LAYER_LABELS[mod.layer]}
                    </span>
                  </div>
                  <p className="text-xs leading-relaxed text-fd-muted-foreground">{mod.description}</p>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pt-1 text-[11px] text-fd-muted-foreground">
                    <span className="flex flex-wrap items-center gap-1">
                      <span className="font-medium text-fd-foreground/80">允许依赖：</span>
                      {mod.allowedDependencies.length === 0 ? (
                        <span className="rounded border border-fd-border bg-fd-background px-1.5 py-0.5">
                          无（底层）
                        </span>
                      ) : (
                        mod.allowedDependencies.map((dep) => (
                          <code
                            key={dep}
                            className="rounded border border-fd-border bg-fd-background px-1.5 py-0.5 text-fd-foreground"
                          >
                            {dep}
                          </code>
                        ))
                      )}
                    </span>
                    <span>不变量：{mod.invariantIds.length} 条</span>
                    <span>能力：{mod.capabilityIds.length} 项</span>
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <a
                    href={viewHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 rounded-md border border-fd-border bg-fd-background px-2.5 py-1 text-xs font-medium text-fd-muted-foreground transition-colors hover:text-fd-foreground"
                  >
                    {L3_VIEWS.has(mod.id) ? `L3: ${viewId}` : 'L2 架构图'}
                    <ArrowUpRight className="size-3" />
                  </a>
                  <button
                    type="button"
                    onClick={() => toggle(mod.id)}
                    aria-expanded={isOpen}
                    className="inline-flex items-center gap-1 rounded-md border border-fd-border bg-fd-background px-2.5 py-1 text-xs font-medium text-fd-foreground transition-colors hover:bg-fd-accent/50"
                  >
                    {isOpen ? (
                      <ChevronDown className="size-3.5" />
                    ) : (
                      <ChevronRight className="size-3.5" />
                    )}
                    {mod.paths.length} 个文件
                  </button>
                </div>
              </div>

              <div
                className={`${isOpen ? 'block' : 'hidden'} border-t border-fd-border bg-fd-muted/20 px-4 py-3`}
              >
                <div className="grid gap-1.5 sm:grid-cols-2">
                  {mod.paths.map((p) => (
                    <div
                      key={p}
                      className="flex items-center gap-1.5 font-mono text-[11px] text-fd-foreground/85"
                    >
                      <FileCode2 className="size-3 shrink-0 text-fd-muted-foreground" />
                      <span className="truncate">{p.replace(/^packages\/engine\/src\//, '')}</span>
                    </div>
                  ))}
                </div>
                {mod.publicModules.length > 0 ? (
                  <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-fd-border/70 pt-2.5 text-[11px] text-fd-muted-foreground">
                    <span>公共子模块：</span>
                    {mod.publicModules.map((pm) => (
                      <code key={pm} className="rounded bg-fd-background px-1.5 py-0.5 text-fd-foreground">
                        {pm}
                      </code>
                    ))}
                  </div>
                ) : null}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
