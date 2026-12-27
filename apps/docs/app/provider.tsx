'use client';

import { useEffect, useState, type ReactNode } from 'react';
import { RootProvider } from 'fumadocs-ui/provider/next';
import {
  SearchDialog, SearchDialogOverlay, SearchDialogHeader, SearchDialogContent,
  SearchDialogInput, SearchDialogClose, SearchDialogList, SearchDialogIcon,
  type SharedProps,
} from 'fumadocs-ui/components/dialog/search';

type Section = { url: string; title: string; text: string };

// Literal substring matching keeps Chinese phrases searchable without a tokenizer.
function HandbookSearch(props: SharedProps) {
  const [query, setQuery] = useState('');
  const [sections, setSections] = useState<Section[]>();
  const [error, setError] = useState<Error>();
  useEffect(() => {
    if (!props.open || sections) return;
    setError(undefined);
    fetch(`${process.env.NEXT_PUBLIC_BASE_PATH ?? ''}/search.json`)
      .then((r) => {
        if (!r.ok) throw new Error();
        return r.json();
      })
      .then(setSections)
      .catch(() => setError(new Error('无法读取搜索索引，请重新打开搜索。')));
  }, [props.open, sections]);

  const term = query.trim().toLowerCase();
  const items = sections?.filter(({ title, text, url }) =>
    term ? `${title}\n${text}`.toLowerCase().includes(term) : !url.includes('#')
  ).sort((a, b) =>
    Number(b.title.toLowerCase().includes(term)) - Number(a.title.toLowerCase().includes(term))
  ).map(({ title, url }) => ({ id: url, type: 'page' as const, content: title, url }));

  return (
    <SearchDialog {...props} search={query} onSearchChange={setQuery} error={error} isLoading={!sections && !error}>
      <SearchDialogOverlay />
      <SearchDialogContent>
        <SearchDialogHeader>
          <SearchDialogIcon /><SearchDialogInput placeholder="搜索标题或正文，如：语义子群" /><SearchDialogClose />
        </SearchDialogHeader>
        <SearchDialogList items={items} Empty={() => <p className="p-5">未找到匹配的章节</p>} />
      </SearchDialogContent>
    </SearchDialog>
  );
}

export function Provider({ children }: { children: ReactNode }) {
  return (
    <RootProvider search={{ SearchDialog: HandbookSearch }} i18n={{
      locale: 'zh',
      translations: {
        'On this page(table of contents)': '本页目录',
        'Search(search trigger)': '搜索手册',
        'Search(search dialog)': '搜索手册',
        'Open Search(search trigger)(aria-label)': '打开搜索',
        'Close Search(search dialog)(aria-label)': '关闭搜索',
        'Search failed(search dialog)': '搜索失败',
        'Skip to Content(skip link)': '跳至正文',
        'Previous Page(pagination)': '上一篇',
        'Next Page(pagination)': '下一篇',
        'Options(aria-label)': '选项',
        'Theme(site menu)': '主题',
        'Toggle Theme(theme switcher)(aria-label)': '切换主题',
        'Light(theme switcher)(aria-label)': '浅色',
        'Dark(theme switcher)(aria-label)': '深色',
        'System(theme switcher)(aria-label)': '跟随系统',
        'Open Sidebar(sidebar)(aria-label)': '打开目录',
        'Close Sidebar(sidebar)(aria-label)': '关闭目录',
        'Collapse Sidebar(sidebar)(aria-label)': '收起目录',
        'Open Sidebar(aria-label)': '打开目录',
        'Close Sidebar(aria-label)': '关闭目录',
        'Hide Sidebar(sidebar)': '隐藏目录',
        'Show Sidebar(sidebar)': '展开目录',
        'Copy Text(code block)(aria-label)': '复制代码',
        'Copied Text(code block)(aria-label)': '已复制代码',
        'Copy Anchor Link(heading anchor)(aria-label)': '复制本节链接',
        'Copied Anchor Link(heading anchor)(aria-label)': '已复制本节链接',
      },
    }}>
      {children}
    </RootProvider>
  );
}
