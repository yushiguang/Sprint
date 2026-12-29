'use client';

import { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, ShieldAlert, ShieldCheck } from 'lucide-react';
import type { InvariantSeverity, SSOTInvariant } from '../../lib/ssot';

const ENFORCEMENT_LABELS: Record<SSOTInvariant['enforcementType'], string> = {
  pytest: 'pytest',
  static: 'static check',
  both: 'pytest + static',
};

export function InvariantsCatalogClient({
  invariants,
  moduleIds,
  defaultSeverity = 'all',
}: {
  invariants: SSOTInvariant[];
  moduleIds: string[];
  defaultSeverity?: 'all' | InvariantSeverity;
}) {
  const [severity, setSeverity] = useState<'all' | InvariantSeverity>(defaultSeverity);
  const [domain, setDomain] = useState<string>('all');
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());

  const counts = useMemo(() => {
    let critical = 0;
    let high = 0;
    for (const inv of invariants) {
      if (inv.severity === 'critical') critical++;
      else high++;
    }
    return { critical, high };
  }, [invariants]);

  const visible = useMemo(
    () =>
      invariants.filter((inv) => {
        if (severity !== 'all' && inv.severity !== severity) return false;
        if (domain !== 'all' && !inv.affectedModules.includes(domain)) return false;
        return true;
      }),
    [invariants, severity, domain],
  );

  const toggle = (id: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  return (
    <div className="not-prose my-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-fd-border bg-fd-muted/30 px-4 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {(['all', 'critical', 'high'] as const).map((opt) => (
            <button
              key={opt}
              type="button"
              onClick={() => setSeverity(opt)}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                severity === opt
                  ? 'border-fd-primary bg-fd-primary text-fd-primary-foreground'
                  : 'border-fd-border bg-fd-background text-fd-muted-foreground hover:text-fd-foreground'
              }`}
            >
              {opt === 'all'
                ? `全部（${invariants.length}）`
                : `${opt}（${counts[opt]}）`}
            </button>
          ))}
        </div>

        <label className="flex items-center gap-2 text-xs text-fd-muted-foreground">
          <span>领域筛选</span>
          <select
            value={domain}
            onChange={(e) => setDomain(e.target.value)}
            className="rounded-md border border-fd-border bg-fd-background px-2 py-1 text-xs text-fd-foreground"
          >
            <option value="all">全部领域</option>
            {moduleIds.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="space-y-3">
        {visible.map((inv) => {
          const isOpen = expanded.has(inv.id);
          const isCritical = inv.severity === 'critical';
          const Icon = isCritical ? ShieldAlert : ShieldCheck;
          const totalChecks = inv.verificationTests.length + inv.staticChecks.length;

          return (
            <div
              key={inv.id}
              className="overflow-hidden rounded-xl border border-fd-border bg-fd-card"
            >
              <div className="space-y-2 px-4 py-3.5">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <Icon
                      className={`size-4 shrink-0 ${
                        isCritical
                          ? 'text-rose-600 dark:text-rose-400'
                          : 'text-amber-600 dark:text-amber-400'
                      }`}
                    />
                    <code className="rounded bg-fd-muted px-1.5 py-0.5 text-xs font-semibold text-fd-foreground">
                      {inv.id}
                    </code>
                    <span className="text-sm font-semibold text-fd-foreground">{inv.title}</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                        isCritical
                          ? 'border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300'
                          : 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300'
                      }`}
                    >
                      {inv.severity}
                    </span>
                    <span className="rounded-full border border-fd-border bg-fd-background px-2 py-0.5 text-[11px] font-medium text-fd-muted-foreground">
                      {ENFORCEMENT_LABELS[inv.enforcementType]}
                    </span>
                  </div>
                </div>

                <p className="text-xs leading-relaxed text-fd-foreground/90">{inv.statement}</p>
                <p className="text-xs leading-relaxed text-fd-muted-foreground">
                  <span className="font-medium text-fd-foreground/75">设计动机：</span>
                  {inv.rationale}
                </p>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex flex-wrap items-center gap-1 text-[11px]">
                    <span className="text-fd-muted-foreground">受影响领域：</span>
                    {inv.affectedModules.map((m) => (
                      <code
                        key={m}
                        className="rounded border border-fd-border bg-fd-background px-1.5 py-0.5 text-fd-foreground"
                      >
                        {m}
                      </code>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => toggle(inv.id)}
                    aria-expanded={isOpen}
                    className="inline-flex items-center gap-1 rounded-md border border-fd-border bg-fd-background px-2 py-1 text-[11px] font-medium text-fd-foreground hover:bg-fd-accent/50"
                  >
                    {isOpen ? (
                      <ChevronDown className="size-3.5" />
                    ) : (
                      <ChevronRight className="size-3.5" />
                    )}
                    验证门禁（{totalChecks}）
                  </button>
                </div>
              </div>

              <div
                className={`${isOpen ? 'block' : 'hidden'} space-y-1.5 border-t border-fd-border bg-fd-muted/20 px-4 py-3`}
              >
                {inv.staticChecks.map((check) => (
                  <div key={check} className="font-mono text-[11px] text-sky-700 dark:text-sky-300">
                    [static] {check}
                  </div>
                ))}
                {inv.verificationTests.map((t) => (
                  <div key={t} className="break-all font-mono text-[11px] text-fd-foreground/85">
                    {t}
                  </div>
                ))}
              </div>
            </div>
          );
        })}
        {visible.length === 0 ? (
          <div className="rounded-xl border border-fd-border bg-fd-card px-4 py-8 text-center text-xs text-fd-muted-foreground">
            没有匹配当前筛选条件的不变量。
          </div>
        ) : null}
      </div>
    </div>
  );
}
