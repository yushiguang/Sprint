'use client';

import { useMemo, useState } from 'react';
import type { CapabilityStatus, SSOTCapability } from '../../lib/ssot';

const STATUS_META: Record<CapabilityStatus, { label: string; className: string }> = {
  shipped: {
    label: 'shipped · 已交付',
    className: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  },
  'pilot-pending': {
    label: 'pilot-pending · 待试验',
    className: 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  },
  experimental: {
    label: 'experimental · 实验项',
    className: 'border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300',
  },
  proposal: {
    label: 'proposal · 拟议中',
    className: 'border-zinc-500/30 bg-zinc-500/10 text-zinc-700 dark:text-zinc-300',
  },
};

export function CapabilitiesMatrixClient({
  capabilities,
  moduleIds,
  defaultStatus = 'all',
}: {
  capabilities: SSOTCapability[];
  moduleIds: string[];
  defaultStatus?: 'all' | CapabilityStatus;
}) {
  const [status, setStatus] = useState<'all' | CapabilityStatus>(defaultStatus);
  const [domain, setDomain] = useState<string>('all');

  const counts = useMemo(() => {
    const map: Record<CapabilityStatus, number> = {
      shipped: 0,
      'pilot-pending': 0,
      experimental: 0,
      proposal: 0,
    };
    for (const c of capabilities) map[c.status]++;
    return map;
  }, [capabilities]);

  const visible = useMemo(
    () =>
      capabilities.filter((cap) => {
        if (status !== 'all' && cap.status !== status) return false;
        if (domain !== 'all' && !cap.moduleIds.includes(domain)) return false;
        return true;
      }),
    [capabilities, status, domain],
  );

  const statusTabs: Array<'all' | CapabilityStatus> = [
    'all',
    'shipped',
    'pilot-pending',
    'experimental',
    'proposal',
  ];

  return (
    <div className="not-prose my-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-fd-border bg-fd-muted/30 px-4 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {statusTabs.map((opt) => (
            <button
              key={opt}
              type="button"
              onClick={() => setStatus(opt)}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                status === opt
                  ? 'border-fd-primary bg-fd-primary text-fd-primary-foreground'
                  : 'border-fd-border bg-fd-background text-fd-muted-foreground hover:text-fd-foreground'
              }`}
            >
              {opt === 'all' ? `全部（${capabilities.length}）` : `${opt}（${counts[opt]}）`}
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

      <div className="overflow-x-auto rounded-xl border border-fd-border bg-fd-card">
        <table className="w-full min-w-[680px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-fd-border bg-fd-muted/40 text-fd-muted-foreground">
              <th className="px-3.5 py-2.5 font-medium">编号</th>
              <th className="px-3.5 py-2.5 font-medium">能力说明</th>
              <th className="px-3.5 py-2.5 font-medium">状态</th>
              <th className="px-3.5 py-2.5 font-medium">关联领域</th>
              <th className="px-3.5 py-2.5 text-right font-medium">验证用例</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-fd-border">
            {visible.map((cap) => {
              const meta = STATUS_META[cap.status];
              return (
                <tr key={cap.id} className="align-top transition-colors hover:bg-fd-muted/20">
                  <td className="whitespace-nowrap px-3.5 py-3 font-mono font-semibold text-fd-foreground">
                    {cap.id}
                  </td>
                  <td className="px-3.5 py-3">
                    <div className="font-semibold text-fd-foreground">{cap.name}</div>
                    <p className="mt-1 leading-relaxed text-fd-muted-foreground">{cap.notes}</p>
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-3">
                    <span
                      className={`inline-flex rounded-full border px-2 py-0.5 text-[11px] font-medium ${meta.className}`}
                    >
                      {meta.label}
                    </span>
                  </td>
                  <td className="px-3.5 py-3">
                    <div className="flex flex-wrap gap-1">
                      {cap.moduleIds.map((m) => (
                        <code
                          key={m}
                          className="rounded border border-fd-border bg-fd-background px-1.5 py-0.5 text-[11px] text-fd-foreground"
                        >
                          {m}
                        </code>
                      ))}
                    </div>
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-3 text-right font-mono text-fd-muted-foreground">
                    {cap.verificationTests.length}
                  </td>
                </tr>
              );
            })}
            {visible.length === 0 ? (
              <tr>
                <td colSpan={5} className="px-4 py-8 text-center text-fd-muted-foreground">
                  没有匹配当前筛选条件的能力项。
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </div>
  );
}
