import Link from 'next/link';
import { ArrowRight, Waypoints } from 'lucide-react';
import { source } from '../lib/source';

// Two families of observations, separated by a curved classification boundary.
function BoundaryPlot() {
  return (
    <svg viewBox="0 0 400 270" className="plot" aria-hidden="true">
      <defs>
        <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">
          <path d="M20 0H0V20" fill="none" stroke="currentColor" opacity=".12" />
        </pattern>
      </defs>
      <rect width="400" height="260" fill="url(#grid)" />
      {[-1, 1].map((sign) => (
        <g key={sign} fill={sign === -1 ? 'var(--color-fd-primary)' : '#dc7547'}>
          {Array.from({ length: 74 }, (_, i) => {
            const x = 200 + sign * 77 + Math.cos(i * 2.4) * Math.sqrt(i) * 11;
            const y = 130 + sign * 20 + Math.sin(i * 2.4) * Math.sqrt(i) * 11;
            return <circle key={i} cx={x} cy={y} r={i % 7 === 0 ? 4.2 : 2.7} opacity={1 - i / 110} />;
          })}
        </g>
      ))}
      <path d="M270 4C83 61 322 196 121 261" stroke="currentColor" fill="none" strokeWidth="2" strokeDasharray="6 5" />
    </svg>
  );
}

export default function Home() {
  return (
    <main className="book">
      <header>
        <span><Waypoints size={21} /> Sprint</span>
        <Link href="/docs/reference">术语与文献 ↗</Link>
      </header>
      <div className="cover">
        <div>
          <small>ENGINEERING HANDBOOK　/　分类与学习</small>
          <h1>分类系统工程手册</h1>
          <p>“能不能退款？可以的话帮我退了。”<br />从一句话里的两个意图出发，看标注如何变成规则、提示词和模型权重，再用线上证据检验每一次改动。</p>
          <Link className="start" href="/docs">从案例开始 <ArrowRight size={17} /></Link>
        </div>
        <BoundaryPlot />
      </div>
      <h2>全书目录</h2>
      <div className="chapters">
        {source.getPageTree().children.map((part, i) => part.type === 'folder' && (
          <section key={i}>
            <h3>{part.name}</h3>
            {part.children.map((item) => item.type === 'page' && (
              <Link key={item.url} href={item.url}>{item.name}<ArrowRight size={15} /></Link>
            ))}
          </section>
        ))}
      </div>
    </main>
  );
}
