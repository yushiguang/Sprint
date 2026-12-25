import type { ReactNode } from 'react';
import { GeistSans } from 'geist/font/sans';
import { GeistMono } from 'geist/font/mono';
import { Provider } from './provider';
import 'katex/dist/katex.min.css';
import './style.css';

export const metadata = {
  title: { default: '分类系统工程手册', template: '%s · 分类系统工程手册' },
  description: '以中文意图分类为例，从语义边界、GEPA 提示词优化到蒸馏训练与灰度反馈。',
};

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="zh-CN" className={`${GeistSans.variable} ${GeistMono.variable}`} suppressHydrationWarning>
      <body className="flex min-h-screen flex-col">
        <Provider>{children}</Provider>
      </body>
    </html>
  );
}
