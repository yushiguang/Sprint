'use client';

import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Compass, Layers, Workflow } from 'lucide-react';

const basePath = (process.env.NEXT_PUBLIC_BASE_PATH ?? '').replace(/\/+$/, '');
const explorerRootUrl = `${basePath}/architecture/`;
const scriptUrl = `${basePath}/likec4-views.js`;

let scriptPromise: Promise<void> | undefined;

function loadLikeC4Webcomponent(): Promise<void> {
  if (typeof window === 'undefined') {
    return Promise.resolve();
  }
  if (window.customElements?.get('likec4-view')) {
    return Promise.resolve();
  }
  if (scriptPromise) {
    return scriptPromise;
  }

  scriptPromise = new Promise<void>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>('script[data-likec4-wc="true"]');
    if (existing) {
      if (window.customElements?.get('likec4-view')) {
        resolve();
        return;
      }
      existing.addEventListener('load', () => resolve(), { once: true });
      existing.addEventListener('error', () => {
        scriptPromise = undefined;
        reject(new Error('无法加载交互式架构图脚本'));
      }, { once: true });
      return;
    }

    const script = document.createElement('script');
    script.src = scriptUrl;
    script.async = true;
    script.dataset.likec4Wc = 'true';
    script.addEventListener('load', () => resolve(), { once: true });
    script.addEventListener('error', () => {
      script.remove();
      scriptPromise = undefined;
      reject(new Error('无法加载交互式架构图脚本'));
    }, { once: true });
    document.head.appendChild(script);
  });

  return scriptPromise;
}

function detectColorScheme(): 'light' | 'dark' {
  if (typeof document === 'undefined') return 'light';
  const root = document.documentElement;
  if (root.classList.contains('dark')) return 'dark';
  if (root.style.colorScheme === 'dark') return 'dark';
  return 'light';
}

export function getExplorerViewUrl(viewId?: string): string {
  if (!viewId) return explorerRootUrl;
  return `${explorerRootUrl}#/view/${encodeURIComponent(viewId)}/`;
}

export function ArchitectureExplorerCard({
  viewId,
  title = '打开全屏交互式架构浏览器',
  description = '支持自由缩放、拖拽、层级钻取、关系追踪、动态流程分步演示与全局检索（独立 LikeC4 SPA）。',
}: {
  viewId?: string;
  title?: string;
  description?: string;
}) {
  const href = getExplorerViewUrl(viewId);
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="not-prose group my-4 flex items-center justify-between gap-4 rounded-xl border border-fd-border bg-fd-card px-5 py-4 transition-colors hover:bg-fd-accent/40"
    >
      <div className="flex min-w-0 items-start gap-3">
        <span className="mt-0.5 flex size-9 shrink-0 items-center justify-center rounded-lg border border-fd-border bg-fd-background text-fd-primary">
          <Compass className="size-4" />
        </span>
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 text-sm font-semibold text-fd-foreground">
            <span>{title}</span>
            <ArrowUpRight className="size-4 text-fd-muted-foreground transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-fd-foreground" />
          </div>
          <p className="mt-1 text-xs leading-relaxed text-fd-muted-foreground">{description}</p>
        </div>
      </div>
      <span className="hidden shrink-0 rounded-md border border-fd-border bg-fd-background px-2.5 py-1 text-xs font-medium text-fd-muted-foreground sm:inline-flex">
        {viewId ? `视图：${viewId}` : '全部 9 个视图'}
      </span>
    </a>
  );
}

export type LikeC4EmbedProps = {
  viewId: string;
  title?: string;
  caption?: string;
  height?: number;
  browser?: boolean;
  dynamicVariant?: 'diagram' | 'sequence';
};

export function LikeC4Embed({
  viewId,
  title,
  caption,
  height = 460,
  browser = true,
  dynamicVariant,
}: LikeC4EmbedProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [colorScheme, setColorScheme] = useState<'light' | 'dark'>('light');
  const [variant, setVariant] = useState<'diagram' | 'sequence' | undefined>(dynamicVariant);

  useEffect(() => {
    setVariant(dynamicVariant);
  }, [dynamicVariant]);

  useEffect(() => {
    setColorScheme(detectColorScheme());
    const observer = new MutationObserver(() => {
      setColorScheme(detectColorScheme());
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class', 'style'],
    });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    let active = true;
    const host = hostRef.current;
    if (!host) return;

    setStatus('loading');
    loadLikeC4Webcomponent()
      .then(() => {
        if (!active || !hostRef.current) return;
        const container = hostRef.current;
        let el = container.querySelector('likec4-view');
        if (!el) {
          el = document.createElement('likec4-view');
          container.replaceChildren(el);
        }
        el.setAttribute('view-id', viewId);
        el.setAttribute('browser', String(browser));
        el.setAttribute('color-scheme', colorScheme);
        if (variant) {
          el.setAttribute('dynamic-variant', variant);
        } else {
          el.removeAttribute('dynamic-variant');
        }
        setStatus('ready');
      })
      .catch(() => {
        if (!active) return;
        setStatus('error');
      });

    return () => {
      active = false;
    };
  }, [viewId, browser, colorScheme, variant]);

  const isDynamic = dynamicVariant !== undefined;
  const Icon = isDynamic ? Workflow : Layers;
  const viewUrl = getExplorerViewUrl(viewId);

  return (
    <figure className="not-prose my-6 overflow-hidden rounded-xl border border-fd-border bg-fd-card">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-fd-border bg-fd-muted/40 px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2 text-xs font-medium text-fd-foreground">
          <Icon className="size-3.5 shrink-0 text-fd-muted-foreground" />
          <span className="truncate">{title ?? viewId}</span>
          <code className="hidden rounded bg-fd-background px-1.5 py-0.5 text-[11px] font-normal text-fd-muted-foreground sm:inline">
            {viewId}
          </code>
        </div>
        <div className="flex items-center gap-2">
          {isDynamic ? (
            <div
              role="group"
              aria-label="动态视图显示模式"
              className="inline-flex rounded-md border border-fd-border bg-fd-background p-0.5 text-[11px]"
            >
              <button
                type="button"
                onClick={() => setVariant('diagram')}
                className={`rounded px-2 py-0.5 transition-colors ${
                  variant === 'diagram'
                    ? 'bg-fd-primary text-fd-primary-foreground'
                    : 'text-fd-muted-foreground hover:text-fd-foreground'
                }`}
              >
                流程图
              </button>
              <button
                type="button"
                onClick={() => setVariant('sequence')}
                className={`rounded px-2 py-0.5 transition-colors ${
                  variant === 'sequence'
                    ? 'bg-fd-primary text-fd-primary-foreground'
                    : 'text-fd-muted-foreground hover:text-fd-foreground'
                }`}
              >
                时序图
              </button>
            </div>
          ) : null}
          <a
            href={viewUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-md border border-fd-border bg-fd-background px-2 py-1 text-[11px] font-medium text-fd-muted-foreground transition-colors hover:text-fd-foreground"
          >
            全屏浏览
            <ArrowUpRight className="size-3" />
          </a>
        </div>
      </div>

      <div className="relative w-full overflow-hidden bg-fd-background" style={{ height }}>
        <div ref={hostRef} className="size-full" />
        {status === 'loading' ? (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 bg-fd-background/80 text-xs text-fd-muted-foreground">
            <span>正在加载交互式架构图（{viewId}）…</span>
          </div>
        ) : null}
        {status === 'error' ? (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-fd-background px-4 text-center text-xs text-fd-muted-foreground">
            <span>嵌入式视图脚本未能加载，请直接打开全屏浏览器查看。</span>
            <a
              href={viewUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-md border border-fd-border bg-fd-card px-2.5 py-1 text-fd-foreground hover:bg-fd-accent/50"
            >
              打开 {viewId}
              <ArrowUpRight className="size-3" />
            </a>
          </div>
        ) : null}
      </div>

      {caption ? (
        <figcaption className="border-t border-fd-border bg-fd-muted/20 px-4 py-2 text-xs leading-relaxed text-fd-muted-foreground">
          {caption}
        </figcaption>
      ) : null}
    </figure>
  );
}
